import pygame

from . import settings
from .dino import Dino
from .obstacle import Obstacle


class Game:
    """Main Dino Runner game controller.

    Can be used in two modes:
    - Human mode: call ``run()`` which handles input, drawing and timing.
    - AI mode: call ``reset()`` and ``step_ai(action)`` in a loop for RL.
    """

    def __init__(self, render: bool = True, ai_mode: bool = False) -> None:
        pygame.init()
        if render:
            pygame.display.set_caption("Dino Runner")
            self.screen = pygame.display.set_mode((settings.WIDTH, settings.HEIGHT))
        else:
            # Headless surface for AI training (no visible window needed)
            self.screen = pygame.Surface((settings.WIDTH, settings.HEIGHT))
        self.clock = pygame.time.Clock()
        self.font = pygame.font.SysFont("arial", 20)
        self.start_ticks = pygame.time.get_ticks()  # for timing difficulty increases
        self.elapsed_seconds: float = 0.0
        self.ai_mode: bool = ai_mode

        # Sprites
        self.all_sprites = pygame.sprite.Group()
        self.obstacles = pygame.sprite.Group()

        self.dino = Dino()
        self.all_sprites.add(self.dino)

        # Game state
        self.running = True
        self.score = 0
        self.best_score = 0
        self.frame_count = 0
        self.game_over = False

    def spawn_obstacle(self) -> None:
        # Ensure more balanced obstacle types for better learning
        obstacle = Obstacle()
        self.obstacles.add(obstacle)
        self.all_sprites.add(obstacle)

    def reset(self) -> None:
        self.all_sprites.empty()
        self.obstacles.empty()

        self.dino = Dino()
        self.all_sprites.add(self.dino)

        self.score = 0
        self.frame_count = 0
        self.game_over = False
        self.start_ticks = pygame.time.get_ticks()
        self.elapsed_seconds = 0.0

    # -------- AI helpers: state, action, reward --------

    def get_state(self) -> list[float]:
        """Return a normalized numeric representation of the current game state.

        Features (normalized for neural network training):
        - Distance to next obstacle (0-1, where 1 = far away)
        - Obstacle width (0-1, normalized by max possible width)
        - Dino vertical position (0-1, normalized by screen height)
        - Dino vertical velocity (normalized)
        - Current speed multiplier (already in reasonable range)
        """
        # Find nearest obstacle ahead
        nearest = None
        min_dx = float("inf")
        for obs in self.obstacles:
            dx = obs.rect.x - self.dino.rect.x
            if dx > 0 and dx < min_dx:
                min_dx = dx
                nearest = obs

        if nearest is None:
            dist_to_obstacle = 1.0  # Max normalized distance (far away)
            obstacle_width = 0.0
            obstacle_height = 0.0
        else:
            # Normalize distance to 0-1 (closer = smaller value)
            dist_to_obstacle = min(min_dx / settings.WIDTH, 1.0)
            obstacle_width = min(nearest.rect.width / 60.0, 1.0)  # Max width ~60
            obstacle_height = min(nearest.rect.height / 60.0, 1.0)  # Max height ~60

        # Normalize dino position and velocity
        dino_y = self.dino.rect.y / settings.HEIGHT  # 0-1 (higher = smaller value)
        dino_vel_y = self.dino.vel_y / 20.0  # Normalize velocity (typical range)

        # Speed multiplier (already reasonable: 1.0-3.0 or so)
        speed_multiplier = 1.0 + 0.2 * int(self.elapsed_seconds // 60)

        return [
            dist_to_obstacle,
            obstacle_width,
            obstacle_height,
            dino_y,
            dino_vel_y,
            speed_multiplier,
        ]

    def apply_action(self, action: int) -> None:
        """Apply a discrete action chosen by an AI agent.

        Actions:
        - 0: do nothing
        - 1: jump
        - 2: duck
        """
        if action == 1:
            # Jump if not already in the air
            if not self.dino.is_jumping:
                self.dino.vel_y = settings.JUMP_STRENGTH
                self.dino.is_jumping = True
        elif action == 2:
            # Duck while on the ground
            if not self.dino.is_jumping:
                self.dino.start_duck()
        else:
            # No-op -> stand up if currently ducking
            self.dino.stop_duck()

    def step_ai(self, action: int) -> tuple[list[float], float, bool]:
        """Advance the game by one frame under AI control.

        Returns:
            state: new state after applying action
            reward: shaped reward for better learning
            done: True if episode ended (collision)
        """
        if self.game_over:
            # Caller should reset; don't advance further
            return self.get_state(), 0.0, True

        # Get state before action for reward shaping
        prev_state = self.get_state()
        prev_dist = prev_state[0]  # normalized distance to obstacle

        # Check obstacle type if there's a close obstacle
        obstacle_type = "none"
        for obs in self.obstacles:
            if obs.rect.x > self.dino.rect.x:
                obstacle_type = obs.kind
                break

        self.apply_action(action)
        self.dino.apply_gravity()
        self.update()

        reward: float = 0.5  # Small base survival reward
        done = self.game_over

        if done:
            reward = -50.0  # Death penalty
        else:
            # Get new state for distance comparison
            new_state = self.get_state()
            new_dist = new_state[0]

            # === STRONG reward shaping based on obstacle type ===
            
            # When obstacle is close (about to hit)
            if prev_dist < 0.35 and obstacle_type != "none":
                
                if obstacle_type == "cactus":
                    # MUST JUMP over cactus
                    if action == 1:  # Jump - correct!
                        reward += 10.0
                    elif action == 2:  # Duck - WRONG!
                        reward -= 5.0
                    else:  # NOOP when close to cactus - dangerous
                        reward -= 3.0
                        
                elif obstacle_type == "bird_low":
                    # MUST DUCK under low bird
                    if action == 2:  # Duck - correct!
                        reward += 10.0
                    elif action == 1:  # Jump - WRONG!
                        reward -= 5.0
                    else:  # NOOP - might be okay depending on height
                        reward -= 1.0
                        
                elif obstacle_type == "bird_high":
                    # Can run under or jump - both okay
                    if action == 0:  # NOOP - good, run under
                        reward += 5.0
                    elif action == 2:  # Duck - also good
                        reward += 3.0
                    # Jump is risky but not wrong
            
            # Bonus for successfully passing an obstacle
            if new_dist > prev_dist and prev_dist < 0.2:
                reward += 5.0  # Just passed an obstacle!
            
            # Small penalty for unnecessary actions when no obstacle
            if obstacle_type == "none" or prev_dist > 0.6:
                if action == 1:  # Jumping for no reason
                    reward -= 0.5
                elif action == 2:  # Ducking for no reason
                    reward -= 0.3

        return self.get_state(), reward, done

    def handle_events(self) -> None:
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                self.running = False

        keys = pygame.key.get_pressed()

        # Restart on game over with R
        if self.game_over and keys[pygame.K_r]:
            self.reset()

        # Pass keys into dino update
        self.dino.update(keys)

    def update(self) -> None:
        if self.game_over:
            return

        self.frame_count += 1
        elapsed_ms = pygame.time.get_ticks() - self.start_ticks
        self.elapsed_seconds = elapsed_ms / 1000.0

        # Score grows with time survived (about 5 points per second)
        self.score = int(self.elapsed_seconds * 5)

        # Difficulty scaling:
        # - In normal (human) mode, speed increases every minute.
        # - In ai_mode, keep speed constant to make learning easier/stationary.
        if self.ai_mode:
            speed_multiplier = 1.0
        else:
            # Every full minute, bump speed by +20% (1.0, 1.2, 1.4, ...)
            speed_multiplier = 1.0 + 0.2 * int(self.elapsed_seconds // 60)
        for obstacle in self.obstacles:
            obstacle.speed = settings.OBSTACLE_SPEED_START * speed_multiplier

        # Spawn obstacles periodically (more frequent in AI mode for better learning)
        spawn_delay = settings.SPAWN_DELAY // 2 if self.ai_mode else settings.SPAWN_DELAY
        if self.frame_count % spawn_delay == 0:
            self.spawn_obstacle()

        self.obstacles.update()

        # Collision detection
        if pygame.sprite.spritecollideany(self.dino, self.obstacles):
            # Update best score when you die
            if self.score > self.best_score:
                self.best_score = self.score
            self.game_over = True

    def draw_ground(self) -> None:
        pygame.draw.line(
            self.screen,
            settings.BLACK,
            (0, settings.GROUND_Y),
            (settings.WIDTH, settings.GROUND_Y),
            2,
        )

    def draw_hud(self) -> None:
        score_surf = self.font.render(f"Score: {self.score}", True, settings.BLACK)
        best_surf = self.font.render(f"Best: {self.best_score}", True, settings.BLACK)
        self.screen.blit(score_surf, (settings.WIDTH - 150, 10))
        self.screen.blit(best_surf, (settings.WIDTH - 150, 30))

        # Controls hint
        controls_text = "Jump: UP/SPACE  Duck: DOWN  Restart: R"
        controls_surf = self.font.render(controls_text, True, settings.BLACK)
        self.screen.blit(controls_surf, (10, 10))

        if self.game_over:
            text = "Game Over - Press R to Restart"
            over_surf = self.font.render(text, True, settings.BLACK)
            rect = over_surf.get_rect(center=(settings.WIDTH // 2, settings.HEIGHT // 2))
            self.screen.blit(over_surf, rect)

    def draw(self) -> None:
        self.screen.fill(settings.WHITE)
        self.draw_ground()
        self.all_sprites.draw(self.screen)
        self.draw_hud()
        pygame.display.flip()

    def run(self) -> None:
        while self.running:
            self.clock.tick(settings.FPS)
            self.handle_events()
            self.update()
            self.draw()

        pygame.quit()
