import sys, cProfile, pstats
sys.path.insert(0, r"C:\work\cave-drone-sim")
from cavesim.sim import Simulator
import agents.정광웅_권순수 as T
sim = Simulator(r"C:\work\cave-drone-sim\maps\rescue_easy", 1, T.Agent, lidar="lite", seed=0)
for i in range(300): sim.step()
pr = cProfile.Profile(); pr.enable()
for i in range(200): sim.step()
pr.disable()
pstats.Stats(pr).sort_stats("cumulative").print_stats(25)
