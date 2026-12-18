"""Where does the lap time go? Per tick: mode, true speed, commanded speed before/after safety."""
import sys, json
sys.path.insert(0, r"C:\work\cave-drone-sim")
import numpy as np
from cavesim.config import SimConfig
from cavesim.sim import Simulator
import agents.정광웅_권순수 as T
seed = int(sys.argv[1]) if len(sys.argv) > 1 else 0
mod = sys.argv[2] if len(sys.argv) > 2 else "agents.정광웅_권순수"
if mod != "agents.정광웅_권순수":
    import importlib; T = importlib.import_module(mod)
import os
for kv in filter(None, os.environ.get("OVR", "").split(",")):
    k, val = kv.split("="); setattr(T, k, float(val)); print("override", k, val, flush=True)
tag = os.environ.get("TAG", "")
raw = {}
orig_safety = T.TeamAgent.safety
def safety(self, obs, pos, v):
    raw["v"] = v.copy(); out = orig_safety(self, obs, pos, v); raw["o"] = out.copy(); return out
T.TeamAgent.safety = safety
sim = Simulator(r"C:\work\cave-drone-sim\maps\rescue_easy", 1, T.Agent, lidar="lite", seed=seed)
rows = []
while sim.step():
    d = sim.drones[0]; ag = sim.agents[0]; v = d.true_vel()
    rows.append((sim.t, ag.mode + str(getattr(ag,'return_stage',0) % 4 if ag.mode=='return' else ''), *v, *raw.get("v", np.zeros(3)), *raw.get("o", np.zeros(3)), *d.trail[-1]))
r = sim.score()
print("SCORE", r["lap_time_s"], r["success"], "rescued", r["rescued_at_s"])
dt = rows[1][0] - rows[0][0]
A = np.array([x[2:] for x in rows], float); M = np.array([x[1] for x in rows])
vxy = np.linalg.norm(A[:, 0:2], axis=1); vz = np.abs(A[:, 2])
rxy = np.linalg.norm(A[:, 3:5], axis=1); rz = np.abs(A[:, 5])
oxy = np.linalg.norm(A[:, 6:8], axis=1); oz = np.abs(A[:, 8])
for m in ["approach", "explore", "search", "return", "home", "landing"]:
    k = np.char.startswith(M.astype(str), m)
    if not k.any(): continue
    T_ = k.sum() * dt; P = A[k, 9:12]; L = np.linalg.norm(np.diff(P, axis=0), axis=1).sum()
    print(f"\n[{m}] {T_:.0f}s  path {L:.0f}m  mean |v|xy {vxy[k].mean():.2f}  mean |vz| {vz[k].mean():.2f}")
    print(f"  time with xy<1: {np.sum(k&(vxy<1))*dt:.0f}s  1-2: {np.sum(k&(vxy>=1)&(vxy<2))*dt:.0f}s  >=2: {np.sum(k&(vxy>=2))*dt:.0f}s")
    print(f"  vertical-dominant (|vz|>0.7): {np.sum(k&(vz>0.7))*dt:.0f}s, of which xy<1: {np.sum(k&(vz>0.7)&(vxy<1))*dt:.0f}s")
    print(f"  commanded xy before safety mean {rxy[k].mean():.2f}, after {oxy[k].mean():.2f}; ticks safety cut xy>0.5: {np.sum(k&(rxy-oxy>0.5))*dt:.0f}s")
    print(f"  commanded z before {rz[k].mean():.2f} after {oz[k].mean():.2f}; ticks safety cut z>0.3: {np.sum(k&(rz-oz>0.3))*dt:.0f}s")
np.save(f"speed_prof{tag}_seed{seed}.npy", np.column_stack([np.array([x[0] for x in rows]), A]))
np.save(f"speed_prof{tag}_seed{seed}_mode.npy", M)
