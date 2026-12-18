import sys, os, json
sys.path.insert(0, r"C:\work\cave-drone-sim")
import numpy as np
from cavesim.sim import Simulator
import agents.정광웅_권순수 as T
for kv in filter(None, os.environ.get("OVR", "").split(",")):
    k, val = kv.split("="); setattr(T, k, float(val))
sim = Simulator(r"C:\work\cave-drone-sim\maps\rescue_easy", 1, T.Agent, lidar="lite", seed=int(sys.argv[1]))
last = None
while sim.step():
    d = sim.drones[0]; ag = sim.agents[0]
    if ag.mode != last or sim.tick % 50 == 0:
        print(f"t={sim.t:6.1f} {ag.mode} stage={ag.return_stage} true={np.round(d.trail[-1],1).tolist()} bat={d.battery:.2f} {ag.plan_fail}", flush=True); last = ag.mode
r = sim.score(); print("SCORE", json.dumps({k: v for k, v in r.items() if k in ("success","lap_time_s","crashed","crash_cause","out_of_course","battery_dead","rescued_at_s","time_s")}))
