import sys, time, json
sys.path.insert(0, r"C:\work\cave-drone-sim")
from cavesim.config import SimConfig
from cavesim.sim import Simulator
import agents.정광웅_권순수 as T
import os
for kv in filter(None, os.environ.get("OVR", "").split(",")):   # e.g. OVR=V_RETURN=3.0,V_CRUISE=3.0
    k, val = kv.split("="); setattr(T, k, float(val)); print("override", k, val, flush=True)
seed = int(sys.argv[1]) if len(sys.argv) > 1 else 0
err = float(sys.argv[2]) if len(sys.argv) > 2 else 0.0      # --target-error, m
sim = Simulator(r"C:\work\cave-drone-sim\maps\rescue_easy", 1, T.Agent, lidar="lite", seed=seed,
                cfg=SimConfig(target_error_m=err))
if err:
    import numpy as np
    print(f"target hint off by {np.linalg.norm(sim.target_hint_offset):.1f} m "
          f"{np.round(sim.target_hint_offset, 1).tolist()}", flush=True)
ts, modes, last = [], [], None
t0 = time.perf_counter()
while True:
    a = time.perf_counter(); ok = sim.step(); ts.append(time.perf_counter() - a)
    ag = sim.agents[0]
    if ag.mode != last:
        print(f"t={sim.t:6.1f}s mode={ag.mode} battery={sim.drones[0].battery:.3f}", flush=True); last = ag.mode
    if not ok: break
import numpy as np
ts = np.array(ts) * 1000
print(f"wall={time.perf_counter()-t0:.0f}s ticks={len(ts)} mean={ts.mean():.0f}ms p95={np.percentile(ts,95):.0f}ms max={ts.max():.0f}ms over100={np.mean(ts>100)*100:.1f}%")
r = sim.score()
print("SCORE", json.dumps({k: v for k, v in r.items() if len(json.dumps(v, default=str)) < 300}, default=str))
print("battery_left", sim.drones[0].battery)
