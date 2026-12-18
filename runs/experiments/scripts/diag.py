import sys, json
sys.path.insert(0, r"C:\work\cave-drone-sim")
import numpy as np
from cavesim.sim import Simulator
import agents.정광웅_권순수 as T
calls = []
orig_plan = T.TeamAgent.plan
def plan(self, pos, goal, goal_r, frontier, window=None):
    p = orig_plan(self, pos, goal, goal_r, frontier, window)
    calls.append((window is not None, len(p)))
    return p
T.TeamAgent.plan = plan
sim = Simulator(r"C:\work\cave-drone-sim\maps\rescue_easy", 1, T.Agent, lidar="lite", seed=0)
ag = sim.agents[0]
while sim.step():
    if sim.tick % 100 == 0 and sim.t > 0 and (sim.t > 280 or sim.tick % 400 == 0):
        d = sim.drones[0]; tp = np.array(d.trail[-1]); op = np.array(d.odom_trail[-1]) if d.odom_trail else tp
        last = calls[-4:]; calls.clear()
        print(f"t={sim.t:5.0f} true={np.round(tp,1).tolist()} drift={np.round(op-tp,1).tolist()} mode={ag.mode} stage={ag.return_stage} "
              f"goal={None if ag.goal is None else np.round(ag.goal,0).tolist()} path={len(ag.path)} plans={last} banned={len(ag.banned)} bat={d.battery:.2f} fail={ag.plan_fail!r}", flush=True)
r = sim.score()
print("SCORE", json.dumps({k: v for k, v in r.items() if len(json.dumps(v, default=str)) < 300}, default=str))
