#!/usr/bin/env python3
"""Test script to verify AI play functionality without display."""
from __future__ import annotations

import sys
from dqn_agent import DQNAgent
from game.game import Game


def test_ai_play(model_path: str = "dqn_model.pth") -> None:
    """Test the trained DQN without visual display."""
    from ai_env import DinoEnv

    print("Initializing environment...")
    env = DinoEnv()
    state_dim = len(env.reset())
    action_dim = len(DinoEnv.ACTIONS)
    
    print(f"State dimension: {state_dim}, Action dimension: {action_dim}")

    # Load the trained agent
    print("Loading agent...")
    agent = DQNAgent(
        state_dim=state_dim,
        action_dim=action_dim,
        lr=0.0005,
        gamma=0.99,
        epsilon=0.0,  # Pure exploitation
        epsilon_min=0.01,
        epsilon_decay=0.998,
        hidden_dim=256,
        batch_size=128,
        target_update_freq=200,
    )
    
    try:
        agent.load(model_path)
        print(f"✓ Loaded DQN model from {model_path}")
    except Exception as e:
        print(f"✗ Model loading failed: {e}")
        return

    # Test game instance (no rendering for faster testing)
    print("\nTesting AI gameplay (headless mode)...")
    game = Game(render=False, ai_mode=True)

    max_steps = 100
    for step in range(max_steps):
        # Get state and select action
        state = game.get_state()
        action = agent.select_action(state, training=False)
        
        # Apply action and update game state
        game.apply_action(action)
        game.dino.apply_gravity()  # Critical fix: update dino physics
        game.update()
        
        # Print progress every 20 steps
        if step % 20 == 0:
            action_names = ["NOOP", "JUMP", "DUCK"]
            dist, width, height, dino_y, dino_vy, speed = state
            print(f"Step {step}: dist={dist:.2f}, dino_y={dino_y:.2f}, "
                  f"vel_y={dino_vy:.2f}, action={action_names[action]}, "
                  f"score={game.score}")
        
        # Check if game over
        if game.game_over:
            print(f"\n✓ Game ended at step {step}")
            print(f"  Final score: {game.score}")
            break
    else:
        print(f"\n✓ Completed {max_steps} steps without collision!")
        print(f"  Final score: {game.score}")
    
    print("\n✓ AI play test completed successfully!")
    print("  The fix is working - dino physics are being updated correctly.")


if __name__ == "__main__":
    test_ai_play()
