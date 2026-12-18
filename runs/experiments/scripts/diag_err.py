"""Diagnose a --target-error run: where the survivor estimate is, how close the detector says we are,
and what mode the agent is in.  python diag_err.py <seed> [error_m]"""
import sys, json
sys.path.insert(0, r"C:\work\cave-drone-sim")
import numpy as np
from cavesim.config import SimConfig
from cavesim.sim import Simulator
import agents.정광웅_권순수 as T

seed = int(sys.argv[1]) if len(sys.argv) > 1 else 0
err = float(sys.argv[2]) if len(sys.argv) > 2 else 20.0
dets = []
orig_see = T.TeamAgent.see_survivor
def see(self, obs):
    for d in obs.detections:
        if d.type == "survivor":
            dets.append(float(np.linalg.norm(d.rel_pos)))
    return orig_see(self, obs)
T.TeamAgent.see_survivor = see

sim = Simulator(r"C:\work\cave-drone-sim\maps\rescue_easy", 1, T.Agent, lidar="lite", seed=seed,
                cfg=SimConfig(target_error_m=err))
truth = sim.target()
print(f"hint off by {np.round(sim.target_hint_offset, 1).tolist()}  truth {np.round(truth, 1).tolist()}", flush=True)
ag = sim.agents[0]
while sim.step():
    if sim.tick % 50 == 0 and sim.t > 150:
        d = sim.drones[0]; tp = np.array(d.trail[-1]); op = np.array(d.odom_trail[-1]) if d.odom_trail else tp
        drift = op - tp
        est = None if ag.survivor is None else np.round(ag.survivor - drift - truth, 1).tolist()   # estimate error, true frame
        print(f"t={sim.t:5.0f} mode={ag.mode} true={np.round(tp, 1).tolist()} to_survivor={np.linalg.norm(tp - truth):.1f} "
              f"det_n={len(dets)} det_min={round(min(dets), 1) if dets else None} est_err={est} n={ag.survivor_n} "
              f"rescued_t={ag.rescued_t} sim_rescued={sim.score()['rescued_at_s']} stage={ag.return_stage} "
              f"bat={d.battery:.2f} fail={ag.plan_fail!r}", flush=True)
        dets.clear()
r = sim.score()
print("SCORE", json.dumps({k: v for k, v in r.items() if len(json.dumps(v, default=str)) < 300}, default=str))
