# 1. Start the SimulationApp FIRST
from omni.isaac.kit import SimulationApp

# Set headless to False if you want to see the window pop up
CONFIG = {"headless": False}
simulation_app = SimulationApp(CONFIG)

# 2. Only AFTER SimulationApp is running, import other Isaac/Omni modules
from omni.isaac.core import World
from omni.isaac.core.objects import DynamicCuboid
import numpy as np


def main():
    # Create a World - this handles the Physics Scene and Stage
    world = World(stage_units_in_meters=1.0)
    world.scene.add_default_ground_plane()

    # Create a simple cube
    fancy_cube = world.scene.add(
        DynamicCuboid(
            prim_path="/World/TestCube",
            name="test_cube",
            position=np.array([0, 0, 1.0]),  # 1 meter in the air
            scale=np.array([0.5, 0.5, 0.5]),
            color=np.array([0, 0, 1.0]),  # Blue
        )
    )

    print("--- Setup Successful! Starting Simulation Loop ---")

    # Reset the world to initialize physics
    world.reset()

    # Run for 500 frames
    for i in range(500):
        world.step(render=True)

        # Every 100 frames, print the cube's position to the console
        if i % 100 == 0:
            position, orientation = fancy_cube.get_world_pose()
            print(f"Frame {i}: Cube is at height {position[2]:.4f}m")

    print("--- Test Complete. Closing... ---")
    simulation_app.close()


if __name__ == "__main__":
    main()