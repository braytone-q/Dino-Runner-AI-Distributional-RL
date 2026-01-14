import random
import pygame

from . import settings


class Obstacle(pygame.sprite.Sprite):
    """
    Obstacle that moves left toward the dino.

    Types:
    - 'cactus': ground obstacle that must be jumped over.
    - 'bird_low': flying obstacle that should be ducked under.
    - 'bird_high': higher flying obstacle that can be run under or jumped over.
    """

    def __init__(self):
        super().__init__()

        # More balanced distribution to encourage learning all actions
        # 40% cactus (requires jumping), 35% low bird (requires ducking), 25% high bird (flexible)
        obstacle_types = ["cactus"] * 4 + ["bird_low"] * 3 + ["bird_high"] * 3
        self.kind = random.choice(obstacle_types)

        if self.kind == "cactus":
            width = random.randint(20, 40)
            height = random.randint(40, 60)
            self.image = pygame.Surface((width, height))
            self.image.fill(settings.BLACK)

            self.rect = self.image.get_rect()
            self.rect.bottom = settings.GROUND_Y
        else:
            # Simple "bird": a smaller rectangle in the air
            width = 40
            height = 25
            self.image = pygame.Surface((width, height))
            self.image.fill(settings.BLACK)

            self.rect = self.image.get_rect()
            # Set different heights for low / high birds
            if self.kind == "bird_low":
                self.rect.centery = settings.GROUND_Y - 25
            else:  # bird_high
                self.rect.centery = settings.GROUND_Y - 60

        self.rect.left = settings.WIDTH + random.randint(0, 80)
        self.speed = settings.OBSTACLE_SPEED_START

    def update(self) -> None:
        self.rect.x -= self.speed

        # Kill when off-screen to free memory
        if self.rect.right < 0:
            self.kill()
