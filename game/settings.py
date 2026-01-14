"""Global settings for the Dino Runner game."""

# Screen
WIDTH: int = 800
HEIGHT: int = 300
FPS: int = 60

# Colors (RGB tuples)
WHITE: tuple[int, int, int] = (255, 255, 255)
BLACK: tuple[int, int, int] = (0, 0, 0)

# Ground
GROUND_Y: int = 260

# Dino physics
GRAVITY: int = 1
JUMP_STRENGTH: int = -18

# Obstacles
OBSTACLE_SPEED_START: int = 7
SPAWN_DELAY: int = 90
