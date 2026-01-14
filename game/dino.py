import pygame

from . import settings


class Dino(pygame.sprite.Sprite):
    """Player-controlled dinosaur that can run and jump."""

    def __init__(self, x: int = 80, y: int | None = None):
        super().__init__()

        # Placeholder rectangles instead of sprite images for now
        self.normal_width = 40
        self.normal_height = 50
        self.duck_width = 50
        self.duck_height = 30

        self.image = pygame.Surface((self.normal_width, self.normal_height))
        self.image.fill(settings.BLACK)

        if y is None:
            y = settings.GROUND_Y - self.normal_height

        self.rect = self.image.get_rect()
        self.rect.x = x
        self.rect.y = y

        # Physics and state
        self.vel_y = 0
        self.is_jumping = False
        self.is_ducking = False

    def handle_input(self, keys: pygame.key.ScancodeWrapper) -> None:
        """Trigger jump / duck based on keyboard input."""
        wants_jump = keys[pygame.K_SPACE] or keys[pygame.K_UP]
        wants_duck = keys[pygame.K_DOWN]

        # Jump
        if wants_jump and not self.is_jumping and not wants_duck:
            self.vel_y = settings.JUMP_STRENGTH
            self.is_jumping = True

        # Duck when on the ground
        if wants_duck and not self.is_jumping:
            self.start_duck()
        else:
            self.stop_duck()

    def start_duck(self) -> None:
        if self.is_ducking:
            return

        self.is_ducking = True
        bottom = self.rect.bottom
        self.image = pygame.Surface((self.duck_width, self.duck_height))
        self.image.fill(settings.BLACK)
        self.rect = self.image.get_rect()
        self.rect.bottom = bottom
        self.rect.x = 80  # keep x consistent

    def stop_duck(self) -> None:
        if not self.is_ducking:
            return

        self.is_ducking = False
        bottom = self.rect.bottom
        self.image = pygame.Surface((self.normal_width, self.normal_height))
        self.image.fill(settings.BLACK)
        self.rect = self.image.get_rect()
        self.rect.bottom = bottom
        self.rect.x = 80

    def apply_gravity(self) -> None:
        self.vel_y += settings.GRAVITY
        self.rect.y += self.vel_y

        # Clamp to ground
        ground_y = settings.GROUND_Y
        if self.rect.bottom >= ground_y:
            self.rect.bottom = ground_y
            self.vel_y = 0
            self.is_jumping = False

    def update(self, keys: pygame.key.ScancodeWrapper) -> None:
        """Update called by sprite groups each frame."""
        self.handle_input(keys)
        self.apply_gravity()
