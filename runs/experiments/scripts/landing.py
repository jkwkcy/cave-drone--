import sys, os, json
sys.path.insert(0, r"C:\work\cave-drone-sim")
import numpy as np
from cavesim.sim import Simulator
import agents.정광웅_권순수 as T
for kv in filter(None, os.environ.get("OVR", "").split(",")):
    k, val = kv.split("="); setattr(T, k, float(val))
raw = {}
_orig = T.TeamAgent.safety
def _safety(self, obs, pos, v):
    raw["v"] = v.copy(); out = _orig(self, obs, pos, v); raw["o"] = out.copy(); return out
T.TeamAgent.safety = _safety
sim = Simulator(r"C:\work\cave-drone-sim\maps\rescue_easy", 1, T.Agent, lidar="lite", seed=int(sys.argv[1]))
while sim.step():
    d = sim.drones[0]; ag = sim.agents[0]
    if ag.mode in ("home", "landing", "landed"):
        print(f"t={sim.t:6.1f} {ag.mode} status={d.status} true={np.round(d.true_pos(),2).tolist()} vel={np.round(d.true_vel(),2).tolist()} "
              f"cmd={np.round(d.cmd.vel,2).tolist()} land={d.cmd.land} raw={np.round(raw.get("v",[0,0,0]),2).tolist()} rd={d.last_obs.range_down if d.last_obs is not None else None:.2f} td={ag.touchdown_t} gps_off={None if ag.gps_off is None else np.round(ag.gps_off,1).tolist()} odom={np.round(obs_pos,1).tolist() if (obs_pos:=d.odom_pos) is not None else None}", flush=True)
d = sim.drones[0]
print("FINAL status", d.status, "pos", np.round(d.true_pos(), 2).tolist(), "hits", d.hits)
print("SCORE", json.dumps(sim.score(), default=str)[:800])
