import sys
import os
import time
from game.game import Game
from game import settings

def test_physics_update():
    print("Initializing Game in AI mode...")
    # Initialize game in AI mode (headless)
    game = Game(render=False, ai_mode=True)
    game.reset()
    
    # Get initial Y position (should be on the ground)
    initial_y = game.dino.rect.y
    print(f"Initial Dino Y: {initial_y} (Ground Y: {settings.GROUND_Y - game.dino.rect.height})")
    
    # Verify we are on the ground
    assert game.dino.rect.bottom == settings.GROUND_Y, "Dino should start on the ground"
    
    print("\nAttempting to JUMP (Action 1)...")
    # Step 1: Action 1 is JUMP
    game.step_ai(1)
    
    print(f"After Jump Command -> Velocity Y: {game.dino.vel_y}")
    
    # Verify velocity was set (this happens in apply_action)
    if game.dino.vel_y >= 0:
        print("FAIL: Dino did not get upward velocity after jump command.")
        return False
        
    print("Stepping forward 5 frames...")
    # Step a few more times with NO-OP to allow physics to move the dino
    for i in range(5):
        game.step_ai(0)
        print(f"Frame {i+1}: Y={game.dino.rect.y}, Vel={game.dino.vel_y}")
        
    final_y = game.dino.rect.y
    
    # Verify Dino actually moved UP (y should be smaller)
    if final_y < initial_y:
        print(f"\nSUCCESS: Dino moved up! (Y: {initial_y} -> {final_y})")
        return True
    else:
        print(f"\nFAIL: Dino did not move! (Y: {initial_y} -> {final_y})")
        print("This indicates that apply_gravity() is likely not being called in step_ai().")
        return False

if __name__ == "__main__":
    success = test_physics_update()
    if not success:
        sys.exit(1)
