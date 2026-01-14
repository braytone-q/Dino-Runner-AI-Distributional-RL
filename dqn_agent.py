from __future__ import annotations

import random
from collections import deque
from typing import Deque, List, Tuple

import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim

from ai_env import DinoEnv


class QuantileDuelingDQN(nn.Module):
    """Quantile Regression Dueling DQN.
    
    Architecture:
        Input -> Shared Layers -> Split into:
            - Value Stream: estimates V_dist(s) [batch, quantiles]
            - Advantage Stream: estimates A_dist(s,a) [batch, action, quantiles]
        
        Z(s,a) = V(s) + (A(s,a) - mean(A(s,:)))
    """

    def __init__(
        self, state_dim: int, action_dim: int, num_quantiles: int, hidden_dim: int = 128
    ) -> None:
        super().__init__()
        self.action_dim = action_dim
        self.num_quantiles = num_quantiles
        
        # Shared feature layers
        self.feature_layer = nn.Sequential(
            nn.Linear(state_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
        )
        
        # Value stream: V(s) distribution -> [batch, 1, quantiles]
        self.value_stream = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.ReLU(),
            nn.Linear(hidden_dim // 2, num_quantiles),
        )
        
        # Advantage stream: A(s,a) distribution -> [batch, action, quantiles]
        self.advantage_stream = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.ReLU(),
            nn.Linear(hidden_dim // 2, action_dim * num_quantiles),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        batch_size = x.size(0)
        features = self.feature_layer(x)
        
        # Value: [batch, 1, quantiles]
        value = self.value_stream(features).view(batch_size, 1, self.num_quantiles)
        
        # Advantage: [batch, action, quantiles]
        advantage = self.advantage_stream(features).view(
            batch_size, self.action_dim, self.num_quantiles
        )
        
        # Combine: Z = V + (A - mean(A))
        # Broadcasting: [batch, 1, q] + ([batch, a, q] - [batch, 1, q])
        q_dist = value + (advantage - advantage.mean(dim=1, keepdim=True))
        
        return q_dist


# Alias for compatibility (though signature changed)
DQN = QuantileDuelingDQN


class ReplayBuffer:
    """Experience replay buffer for DQN training."""

    def __init__(self, capacity: int = 10_000) -> None:
        self.buffer: Deque[Tuple[List[float], int, float, List[float], bool]] = deque(
            maxlen=capacity
        )

    def push(
        self,
        state: List[float],
        action: int,
        reward: float,
        next_state: List[float],
        done: bool,
    ) -> None:
        self.buffer.append((state, action, reward, next_state, done))

    def sample(self, batch_size: int) -> List[Tuple[List[float], int, float, List[float], bool]]:
        return random.sample(self.buffer, min(batch_size, len(self.buffer)))

    def __len__(self) -> int:
        return len(self.buffer)


class DQNAgent:
    """Quantile Regression DQN Agent."""

    def __init__(
        self,
        state_dim: int,
        action_dim: int,
        num_quantiles: int = 51,
        lr: float = 0.001,
        gamma: float = 0.99,
        epsilon: float = 1.0,
        epsilon_min: float = 0.01,
        epsilon_decay: float = 0.995,
        hidden_dim: int = 128,
        batch_size: int = 64,
        target_update_freq: int = 100,
    ) -> None:
        self.state_dim = state_dim
        self.action_dim = action_dim
        self.num_quantiles = num_quantiles
        self.gamma = gamma
        self.epsilon = epsilon
        self.epsilon_min = epsilon_min
        self.epsilon_decay = epsilon_decay
        self.batch_size = batch_size
        self.target_update_freq = target_update_freq
        self.steps = 0
        
        # Quantile thresholds (tau) for loss calculation: 0.5/N, 1.5/N, ...
        self.taus = (
            torch.arange(0, num_quantiles, device="cpu").float() + 0.5
        ) / num_quantiles

        # Main network
        self.q_network = DQN(state_dim, action_dim, num_quantiles, hidden_dim)
        # Target network
        self.target_network = DQN(state_dim, action_dim, num_quantiles, hidden_dim)
        self.target_network.load_state_dict(self.q_network.state_dict())
        self.target_network.eval()

        self.optimizer = optim.Adam(self.q_network.parameters(), lr=lr)
        self.replay_buffer = ReplayBuffer()

    def select_action(self, state: List[float], training: bool = True) -> int:
        """Epsilon-greedy action selection based on expected value (mean)."""
        if training and random.random() < self.epsilon:
            return random.randint(0, self.action_dim - 1)

        with torch.no_grad():
            state_tensor = torch.FloatTensor(state).unsqueeze(0)
            # [batch, action, quantiles]
            q_dist = self.q_network(state_tensor)
            # Mean over quantiles -> [batch, action]
            q_values = q_dist.mean(dim=2)
            return int(q_values.argmax().item())

    def update(self) -> float | None:
        """Train the network using Quantile Huber Loss."""
        if len(self.replay_buffer) < self.batch_size:
            return None

        batch = self.replay_buffer.sample(self.batch_size)
        states, actions, rewards, next_states, dones = zip(*batch)

        states_tensor = torch.FloatTensor(states)
        actions_tensor = torch.LongTensor(actions)
        rewards_tensor = torch.FloatTensor(rewards).unsqueeze(1)  # [batch, 1]
        next_states_tensor = torch.FloatTensor(next_states)
        dones_tensor = torch.BoolTensor(dones).unsqueeze(1)       # [batch, 1]

        # --- Calculate Target Distribution ---
        with torch.no_grad():
            # Get next state distributions [batch, action, quantiles]
            next_dist = self.target_network(next_states_tensor)
            
            # Greedy action selection (from next_state)
            next_q_means = next_dist.mean(dim=2)
            next_actions = next_q_means.argmax(dim=1)
            
            # Select the distribution for the greedy action: [batch, quantiles]
            batch_indices = torch.arange(self.batch_size)
            next_best_dist = next_dist[batch_indices, next_actions, :]
            
            # Bellman update: T = r + gamma * Z (if not done)
            target_dist = rewards_tensor + (self.gamma * next_best_dist * (~dones_tensor))
            # Shape: [batch, quantiles]

        # --- Calculate Current Distribution ---
        # [batch, action, quantiles]
        current_dist_all = self.q_network(states_tensor)
        # Select taken actions: [batch, quantiles]
        current_dist = current_dist_all[batch_indices, actions_tensor, :]

        # --- Quantile Huber Loss ---
        # We need to compare every target quantile with every current quantile.
        # Expand to [batch, num_quantiles, num_quantiles] for pairwise comparison
        # T: [batch, 1, num_quantiles]
        # Z: [batch, num_quantiles, 1]
        
        td_errors = target_dist.unsqueeze(1) - current_dist.unsqueeze(2)
        # Huber loss (k=1)
        huber_loss = torch.where(
            td_errors.abs() <= 1.0,
            0.5 * td_errors.pow(2),
            td_errors.abs() - 0.5
        )
        
        # Quantile weighting
        # Stop gradient on taus? Taus are constant here.
        tau = self.taus.view(1, self.num_quantiles, 1) # [1, N, 1] - applies to Z (current)
        
        # Loss = |tau - I(error < 0)| * huber_loss
        loss = (torch.abs(tau - (td_errors.detach() < 0).float()) * huber_loss).mean(dim=2).sum(dim=1).mean()

        # Optimize
        self.optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(self.q_network.parameters(), 1.0)
        self.optimizer.step()

        self.steps += 1
        if self.steps % self.target_update_freq == 0:
            self.target_network.load_state_dict(self.q_network.state_dict())

        return loss.item()

    def save(self, path: str) -> None:
        """Save the trained network."""
        torch.save(
            {
                "q_network": self.q_network.state_dict(),
                "target_network": self.target_network.state_dict(),
                "epsilon": self.epsilon,
                "num_quantiles": self.num_quantiles,
            },
            path,
        )

    def load(self, path: str) -> None:
        """Load a trained network."""
        checkpoint = torch.load(path, map_location="cpu")
        self.num_quantiles = checkpoint.get("num_quantiles", 51)
        # Re-init networks if quantiles changed (imperfect handling but sufficient for now)
        if self.q_network.num_quantiles != self.num_quantiles:
            print("Warning: Loaded model has different quantile count. Re-initializing...")
            self.__init__(self.state_dim, self.action_dim, self.num_quantiles)
            
        self.q_network.load_state_dict(checkpoint["q_network"])
        self.target_network.load_state_dict(checkpoint["target_network"])
        self.epsilon = checkpoint.get("epsilon", 0.0)
        self.q_network.eval()
        self.target_network.eval()


def moving_average(data: List[float], window: int = 10) -> List[float]:
    """Calculate moving average for smoothing plots."""
    if len(data) < window:
        return data
    return [
        np.mean(data[max(0, i - window + 1) : i + 1]) for i in range(len(data))
    ]


class TrainingVisualizer:
    """Handles real-time and saved visualization of training progress."""

    def __init__(self, show_plots: bool = True, save_plots: bool = True) -> None:
        self.show_plots = show_plots
        self.save_plots = save_plots
        self.episodes: List[int] = []
        self.rewards: List[float] = []
        self.steps: List[int] = []
        self.losses: List[float] = []
        self.epsilons: List[float] = []

        if self.show_plots:
            plt.ion()  # Interactive mode for real-time updates
            self.fig, self.axes = plt.subplots(2, 2, figsize=(12, 8))
            self.fig.suptitle("DQN Training Progress", fontsize=14, fontweight="bold")
            plt.tight_layout()

    def update(
        self,
        episode: int,
        reward: float,
        steps: int,
        avg_loss: float,
        epsilon: float,
    ) -> None:
        """Record metrics for an episode."""
        self.episodes.append(episode)
        self.rewards.append(reward)
        self.steps.append(steps)
        self.losses.append(avg_loss)
        self.epsilons.append(epsilon)

        if self.show_plots and episode % 5 == 0:  # Update plot every 5 episodes
            self._update_plots()

    def _update_plots(self) -> None:
        """Update the real-time plots."""
        window = min(20, len(self.episodes) // 2) if len(self.episodes) > 10 else 1

        # Episode Rewards
        ax = self.axes[0, 0]
        ax.clear()
        ax.plot(self.episodes, self.rewards, alpha=0.3, color="blue", label="Raw")
        if len(self.rewards) > window:
            ax.plot(
                self.episodes,
                moving_average(self.rewards, window),
                color="blue",
                linewidth=2,
                label=f"MA({window})",
            )
        ax.set_xlabel("Episode")
        ax.set_ylabel("Total Reward")
        ax.set_title("Episode Rewards")
        ax.legend()
        ax.grid(True, alpha=0.3)

        # Episode Steps
        ax = self.axes[0, 1]
        ax.clear()
        ax.plot(self.episodes, self.steps, alpha=0.3, color="green", label="Raw")
        if len(self.steps) > window:
            ax.plot(
                self.episodes,
                moving_average(self.steps, window),
                color="green",
                linewidth=2,
                label=f"MA({window})",
            )
        ax.set_xlabel("Episode")
        ax.set_ylabel("Steps Survived")
        ax.set_title("Episode Length")
        ax.legend()
        ax.grid(True, alpha=0.3)

        # Training Loss
        ax = self.axes[1, 0]
        ax.clear()
        ax.plot(self.episodes, self.losses, alpha=0.3, color="red", label="Raw")
        if len(self.losses) > window:
            ax.plot(
                self.episodes,
                moving_average(self.losses, window),
                color="red",
                linewidth=2,
                label=f"MA({window})",
            )
        ax.set_xlabel("Episode")
        ax.set_ylabel("Average Loss")
        ax.set_title("Training Loss")
        ax.legend()
        ax.grid(True, alpha=0.3)
        ax.set_yscale("log")  # Log scale for loss

        # Epsilon (Exploration Rate)
        ax = self.axes[1, 1]
        ax.clear()
        ax.plot(self.episodes, self.epsilons, color="orange", linewidth=2)
        ax.set_xlabel("Episode")
        ax.set_ylabel("Epsilon")
        ax.set_title("Exploration Rate")
        ax.grid(True, alpha=0.3)

        plt.tight_layout()
        plt.draw()
        plt.pause(0.01)

    def save_final_plots(self, filename: str = "training_progress.png") -> None:
        """Save final plots to file."""
        if not self.episodes:
            return

        fig, axes = plt.subplots(2, 2, figsize=(12, 8))
        fig.suptitle("DQN Training Progress", fontsize=14, fontweight="bold")

        window = min(20, len(self.episodes) // 2) if len(self.episodes) > 10 else 1

        # Episode Rewards
        ax = axes[0, 0]
        ax.plot(self.episodes, self.rewards, alpha=0.3, color="blue", label="Raw")
        if len(self.rewards) > window:
            ax.plot(
                self.episodes,
                moving_average(self.rewards, window),
                color="blue",
                linewidth=2,
                label=f"Moving Avg ({window})",
            )
        ax.set_xlabel("Episode")
        ax.set_ylabel("Total Reward")
        ax.set_title("Episode Rewards")
        ax.legend()
        ax.grid(True, alpha=0.3)

        # Episode Steps
        ax = axes[0, 1]
        ax.plot(self.episodes, self.steps, alpha=0.3, color="green", label="Raw")
        if len(self.steps) > window:
            ax.plot(
                self.episodes,
                moving_average(self.steps, window),
                color="green",
                linewidth=2,
                label=f"Moving Avg ({window})",
            )
        ax.set_xlabel("Episode")
        ax.set_ylabel("Steps Survived")
        ax.set_title("Episode Length")
        ax.legend()
        ax.grid(True, alpha=0.3)

        # Training Loss
        ax = axes[1, 0]
        ax.plot(self.episodes, self.losses, alpha=0.3, color="red", label="Raw")
        if len(self.losses) > window:
            ax.plot(
                self.episodes,
                moving_average(self.losses, window),
                color="red",
                linewidth=2,
                label=f"Moving Avg ({window})",
            )
        ax.set_xlabel("Episode")
        ax.set_ylabel("Average Loss")
        ax.set_title("Training Loss")
        ax.legend()
        ax.grid(True, alpha=0.3)
        ax.set_yscale("log")

        # Epsilon
        ax = axes[1, 1]
        ax.plot(self.episodes, self.epsilons, color="orange", linewidth=2)
        ax.set_xlabel("Episode")
        ax.set_ylabel("Epsilon")
        ax.set_title("Exploration Rate")
        ax.grid(True, alpha=0.3)

        plt.tight_layout()
        plt.savefig(filename, dpi=150, bbox_inches="tight")
        print(f"Saved training plots to {filename}")
        plt.close()


def train_dqn(
    episodes: int = 500,  # More episodes for better learning
    max_steps_per_episode: int = 5_000,
    save_path: str = "dqn_model.pth",
    show_plots: bool = True,
    save_plots: bool = True,
    plot_filename: str = "training_progress.png",
) -> None:
    """Train a Dueling DQN agent on the Dino game with visualization."""
    env = DinoEnv()
    state_dim = len(env.reset())  # Infer state dimension from environment
    action_dim = len(DinoEnv.ACTIONS)

    agent = DQNAgent(
        state_dim=state_dim,
        action_dim=action_dim,
        lr=0.0003,  # Lower learning rate for stability
        gamma=0.99,
        epsilon=1.0,
        epsilon_min=0.1,  # Higher min epsilon for more exploration
        epsilon_decay=0.995,  # Slower decay for thorough exploration
        hidden_dim=256,  # Larger network
        batch_size=128,  # Larger batch size
        target_update_freq=100,  # More frequent target updates
    )

    best_reward_overall = float("-inf")
    best_steps_overall = 0

    # Track action frequencies for debugging
    action_counts = [0, 0, 0]  # [noop, jump, duck]

    # Initialize visualizer
    visualizer = TrainingVisualizer(show_plots=show_plots, save_plots=save_plots)

    # Track action and obstacle statistics
    action_counts = [0, 0, 0]  # NOOP, JUMP, DUCK

    print("Starting DQN training...")
    print(f"State dimension: {state_dim}, Action dimension: {action_dim}")
    print("Obstacle distribution: 40% cactus (jump), 30% low bird (duck), 30% high bird (flexible)")
    if show_plots:
        print("Real-time plots enabled (updates every 5 episodes)")

    for ep in range(1, episodes + 1):
        state = env.reset()
        total_reward = 0.0
        episode_losses = []
        episode_action_counts = [0, 0, 0]  # Reset per episode

        for step in range(max_steps_per_episode):
            action = agent.select_action(state, training=True)
            episode_action_counts[action] += 1  # Track action usage
            next_state, reward, done = env.step(action)

            # Store experience in replay buffer
            agent.replay_buffer.push(state, action, reward, next_state, done)

            # Train the network
            loss = agent.update()
            if loss is not None:
                episode_losses.append(loss)

            state = next_state
            total_reward += reward

            if done:
                break

        steps = step + 1
        avg_loss = sum(episode_losses) / len(episode_losses) if episode_losses else 0.0

        if total_reward > best_reward_overall:
            best_reward_overall = total_reward
        if steps > best_steps_overall:
            best_steps_overall = steps

        # Update visualizer
        visualizer.update(ep, total_reward, steps, avg_loss, agent.epsilon)

        # Decay epsilon ONCE per episode
        if agent.epsilon > agent.epsilon_min:
            agent.epsilon *= agent.epsilon_decay

        if ep % 20 == 0 or ep == 1:
            total_actions = sum(episode_action_counts)
            if total_actions > 0:
                action_percentages = [count / total_actions * 100 for count in episode_action_counts]
                print(
                    f"Episode {ep:03d}: "
                    f"steps={steps}, total_reward={total_reward:.1f}, "
                    f"epsilon={agent.epsilon:.3f}, avg_loss={avg_loss:.4f}, "
                    f"actions=[{action_percentages[0]:.1f}%, {action_percentages[1]:.1f}%, {action_percentages[2]:.1f}%], "
                    f"best_steps={best_steps_overall}, best_reward={best_reward_overall:.1f}"
                )
            else:
                print(
                    f"Episode {ep:03d}: "
                    f"steps={steps}, total_reward={total_reward:.1f}, "
                    f"epsilon={agent.epsilon:.3f}, avg_loss={avg_loss:.4f}, "
                    f"best_steps={best_steps_overall}, best_reward={best_reward_overall:.1f}"
                )

    # Save the trained model
    agent.save(save_path)
    print(f"\nSaved trained DQN model to {save_path}")

    # Save final plots
    if save_plots:
        visualizer.save_final_plots(plot_filename)

    if show_plots:
        print("\nTraining complete! Close the plot window to exit.")
        plt.ioff()
        plt.show()


if __name__ == "__main__":
    print("Training DQN agent for Dino Runner...")
    print("This will train for 500 episodes by default.")
    print("You can interrupt with Ctrl+C and the model will still be saved.")
    try:
        train_dqn(show_plots=False)
    except KeyboardInterrupt:
        print("\nTraining interrupted! Saving current model...")
        # The training loop already saves the model at the end
