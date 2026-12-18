"""Print every collision: time, mode, true position, velocity, commanded velocity."""
import sys, os
sys.path.insert(0, r"C:\work\cave-drone-sim")
import numpy as np
from cavesim.config import SimConfig
from cavesim.sim import Simulator
import importlib
T = importlib.import_module(os.environ.get("MOD", "agents.정광웅_권순수"))
if os.environ.get("PIDLOG"): T.LOG = __import__("pathlib").Path(os.environ["PIDLOG"])
for kv in filter(None, os.environ.get("OVR", "").split(",")):
    k, val = kv.split("="); setattr(T, k, float(val))
seed = int(sys.argv[1]); err = float(sys.argv[2]) if len(sys.argv) > 2 else 0.0
sim = Simulator(r"C:\work\cave-drone-sim\maps\rescue_easy", 1, T.Agent, lidar="lite", seed=seed,
                cfg=SimConfig(target_error_m=err))
prev = []; hist = []; lastm = None
while sim.step():
    d = sim.drones[0]; ag = sim.agents[0]
    if getattr(ag, "mode", "pid") != lastm:
        print(f'MODE t={sim.t:.1f} {getattr(ag, "mode", "pid")}', flush=True); lastm = getattr(ag, "mode", "pid")
    hist.append((sim.t, getattr(ag, "mode", "pid"), np.round(d.trail[-1], 1).tolist(), np.round(d.true_vel(), 1).tolist(),
                 np.round(d.cmd.vel, 1).tolist()))
    hist = hist[-12:]
    if d.hits != prev:
        print(f"HIT #{len(d.hits)} {d.hits[-1]:.2f} m/s")
        for h in hist[-8:]: print("   t=%.1f %s pos=%s vel=%s cmd=%s" % h)
        prev = list(d.hits)
r = sim.score(); print("SCORE", r["lap_time_s"], r["success"], "rescued", r["rescued_at_s"], "worst", r["worst_hit_ms"], "final_dist", round(float(np.linalg.norm((d.true_pos()-sim.base)[:2])) if hasattr(sim,"base") else -1, 2))
