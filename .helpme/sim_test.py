from dotenv import load_dotenv
load_dotenv()

# "headless": False will open a window. Set to True for a pure CLI test.
from isaacsim import SimulationApp
simulation_app = SimulationApp({"headless": True})

from omni.isaac.core import World
from omni.isaac.core.objects import DynamicCuboid
import numpy as np


print("Isaac Sim initialized successfully!")

world = World(stage_units_in_meters=1.0)
world.scene.add_default_ground_plane()

cube = DynamicCuboid(
    prim_path="/World/Cube",
    name="test_cube",
    position=np.array([0, 0, 1.0]),
    scale=np.array([0.5, 0.5, 0.5]),
    color=np.array([1.0, 0, 0]),  # Red
)

print("Starting simulation loop...")
for i in range(100):
    world.step(render=True)
    if i % 20 == 0:
        pos, _ = cube.get_world_pose()
        print(f"Step {i}: Cube height is {pos[2]:.4f}m")

print("Test complete. Closing...")
simulation_app.close()
