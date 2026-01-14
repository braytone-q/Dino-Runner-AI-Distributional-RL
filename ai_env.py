from __future__ import annotations

from typing import List, Tuple

from game.game import Game


class DinoEnv:
    """Reinforcement-learning friendly wrapper around the Dino Game.

    Interface:
        - reset() -> state
        - step(action) -> (next_state, reward, done)

    Actions:
        0: do nothing
        1: jump
        2: duck
    """

    ACTIONS = [0, 1, 2]

    def __init__(self, stack_size: int = 4, render: bool = False) -> None:
        # Use headless mode by default for faster training.
        # ai_mode=True freezes difficulty scaling to make learning easier.
        self.game = Game(render=render, ai_mode=True)
        self.stack_size = stack_size
        self.state_buffer: List[float] = []

    def reset(self) -> List[float]:
        """Reset the environment and return the initial state."""
        self.game.reset()
        initial_state = self.game.get_state()
        # Stack the initial state 4 times to fill the buffer
        self.state_buffer = initial_state * self.stack_size
        return list(self.state_buffer)

    def step(self, action: int) -> Tuple[List[float], float, bool]:
        """Apply an action and advance the environment by one frame."""
        next_state_single, reward, done = self.game.step_ai(action)
        
        # Remove oldest frame features
        frame_size = len(next_state_single)
        self.state_buffer = self.state_buffer[frame_size:] + next_state_single
        
        return list(self.state_buffer), reward, done

