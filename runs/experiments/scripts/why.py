"""Why did a run fail: the simulator's own verdict fields. python why.py MODULE seed"""
import sys, os, json, importlib, pathlib
sys.path.insert(0, r"C:\work\cave-drone-sim")
from cavesim.sim import Simulator
T = importlib.import_module(sys.argv[1]); seed = int(sys.argv[2])
if hasattr(T, "LOG"): T.LOG = pathlib.Path(os.devnull)
sim = Simulator(r"C:\work\cave-drone-sim\maps\rescue_easy", 1, T.Agent, lidar="lite", seed=seed)
while sim.step(): pass
r = sim.score()
print("seed", seed, {k: r[k] for k in ("success", "lap_time_s", "rescued_at_s", "crashed", "crash_cause", "battery_dead", "out_of_course", "returned", "time_s")}, "battery", round(sim.drones[0].battery, 3))
