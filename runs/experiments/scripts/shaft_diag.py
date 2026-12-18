"""Shaft climb in detail: every 0.5 s between T0 and T1 - true pos, goal, path, command."""
import sys, os
sys.path.insert(0, r"C:\work\cave-drone-sim")
import numpy as np
from cavesim.sim import Simulator
from cavesim.config import SimConfig
import agents.정광웅_권순수 as T
for kv in filter(None, os.environ.get("OVR", "").split(",")):
    k, val = kv.split("="); setattr(T, k, float(val)); print("override", k, val, flush=True)
seed = int(sys.argv[1]); T0, T1 = float(sys.argv[2]), float(sys.argv[3])
err = float(sys.argv[4]) if len(sys.argv) > 4 else 0.0
raw = {}
orig = T.TeamAgent.safety
def safety(self, obs, pos, v):
    raw["v"] = v.copy(); out = orig(self, obs, pos, v); raw["o"] = out.copy(); return out
T.TeamAgent.safety = safety
sim = Simulator(r"C:\work\cave-drone-sim\maps\rescue_easy", 1, T.Agent, lidar="lite", seed=seed, cfg=SimConfig(target_error_m=err))
while sim.step() and sim.t < T1:
    if sim.t < T0 or sim.tick % 5: continue
    d = sim.drones[0]; ag = sim.agents[0]; p = np.array(d.trail[-1]); v = d.true_vel()
    pos = np.asarray(ag.crumbs[-1])
    g = None if ag.goal is None else np.round(ag.goal - pos, 1).tolist()
    pl = len(ag.path)
    print(f"t={sim.t:6.1f} {ag.mode:7s} true={np.round(p,1).tolist()} v={np.round(v,1).tolist()} goal_rel={g} path_n={pl} "
          f"cmd={np.round(raw.get('v',[0,0,0]),1).tolist()}->{np.round(raw.get('o',[0,0,0]),1).tolist()} {ag.plan_fail} out_s={d.out_s:.1f} status={d.status}", flush=True)
