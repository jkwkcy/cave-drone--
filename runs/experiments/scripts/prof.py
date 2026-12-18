import sys, time, cProfile, pstats
sys.path.insert(0, r"C:\work\cave-drone-sim")
from cavesim.sim import Simulator
import agents.정광웅_권순수 as T
N = int(sys.argv[1]) if len(sys.argv) > 1 else 600
acc = {"agent": 0.0, "upd": 0.0, "plan": 0.0, "safe": 0.0}
def wrap(name, f):
    def g(*a, **k):
        t = time.perf_counter(); r = f(*a, **k); acc[name] += time.perf_counter() - t; return r
    return g
T.TeamAgent.step = wrap("agent", T.TeamAgent.step)
T.TeamAgent.update_map = wrap("upd", T.TeamAgent.update_map)
T.TeamAgent.plan = wrap("plan", T.TeamAgent.plan)
T.TeamAgent.safety = wrap("safe", T.TeamAgent.safety)
sim = Simulator(r"C:\work\cave-drone-sim\maps\rescue_easy", 1, T.Agent, lidar="lite", seed=0)
t0 = time.perf_counter(); vs = 0.0
for i in range(N):
    if not sim.step(): break
    a = time.perf_counter(); sim.viewer_state(); vs += time.perf_counter() - a
tot = time.perf_counter() - t0
print(f"ticks={sim.tick} sim_t={sim.t:.0f}s wall={tot:.1f}s per_tick={1000*tot/sim.tick:.0f}ms (budget 100ms)")
for k, v in acc.items(): print(f"  {k}: {1000*v/sim.tick:.1f} ms/tick")
print(f"  viewer_state: {1000*vs/sim.tick:.1f} ms/tick")
print("mode", sim.agents[0].mode if hasattr(sim,'agents') else '?')
