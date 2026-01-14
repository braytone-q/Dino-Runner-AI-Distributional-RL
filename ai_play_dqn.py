from __future__ import annotations

import pygame

from dqn_agent import DQNAgent
from game.game import Game
from game import settings


def watch_dqn_play(episodes: int = 3, model_path: str = "dqn_model.pth") -> None:
    """Load a trained DQN and watch it play the game visually."""
    from ai_env import DinoEnv

    # Use DinoEnv with rendering enabled to handle frame stacking correctly
    env = DinoEnv(render=True)
    state_dim = len(env.reset())
    action_dim = len(DinoEnv.ACTIONS)

    # Load the trained agent
    agent = DQNAgent(
        state_dim=state_dim,
        action_dim=action_dim,
        lr=0.0003,
        gamma=0.99,
        epsilon=0.0,
        hidden_dim=256,
        batch_size=128,
        target_update_freq=100,
    )
    try:
        agent.load(model_path)
        print(f"Loaded DQN model from {model_path}")
    except RuntimeError as e:
        print(f"Error loading model: {e}")
        return
    
    for ep in range(1, episodes + 1):
        print(f"Starting DQN play episode {ep}/{episodes}")
        state = env.reset()

        running = True
        while running and env.game.running:
            # Basic event handling
            for event in pygame.event.get():
                if event.type == pygame.QUIT:
                    running = False
                    env.game.running = False

            # Choose action from current STACKED state
            action = agent.select_action(state, training=False)

            # Debug output every 30 frames
            if env.game.frame_count % 30 == 0:
                # We can't easily decompose the stacked state for printing, 
                # but we can get the latest single frame if needed.
                latest_frame = env.game.get_state()
                dist = latest_frame[0]
                action_names = ["NOOP", "JUMP", "DUCK"]
                
                obstacle_type = "none"
                for obs in env.game.obstacles:
                    if obs.rect.x > env.game.dino.rect.x:
                        obstacle_type = obs.kind
                        break
                
                print(f"Frame {env.game.frame_count}: dist={dist:.2f}, obstacle={obstacle_type}, action={action_names[action]}")

            # Step one frame with AI control
            # env.step handles applying action, gravity, update, and DRAWING if render=True
            state, reward, done = env.step(action)
            
            # Draw the game (DinoEnv calls game.update, but we need to call draw)
            env.game.draw()

            # Respect the game's FPS
            env.game.clock.tick(settings.FPS)

            if done:
                print(
                    f"DQN episode {ep} ended with score={env.game.score}, "
                    f"best_score={env.game.best_score}"
                )
                pygame.time.delay(1000)
                break

    pygame.quit()


if __name__ == "__main__":
    watch_dqn_play(episodes=3)
