"""team1_v6d.py from v6c: the spot we hover at is never cut out by the rock-overhead rule; softer touchdown."""
import re
src=open("C:/work/cave-drone-sim/agents/team1_v6c.py",encoding="utf-8").read()
def rep(a,b):
    global src
    assert src.count(a)==1,(src.count(a),a); src=src.replace(a,b)
rep('''            freem &= inbox.reshape(-1) | above | ~near.reshape(-1)''','''            # where we are is in the course, seen ceiling or not: the LiDAR never sees straight up,
            # and with every voxel round us cut out (and no sinking without rock overhead) we had
            # hovered in one spot for 500 s
            ci = M.ijk(pos[None])[0] - base_ijk
            r = int(HERE_M / RES)
            here = np.zeros(shp, bool)
            a3, b3 = np.clip(ci - r, 0, shp), np.clip(ci + r + 1, 0, shp)
            here[a3[0]:b3[0], a3[1]:b3[1], a3[2]:b3[2]] = True
            freem &= inbox.reshape(-1) | above | ~near.reshape(-1) | here.reshape(-1)''')
rep('MOUTH_M = 25.0 ','HERE_M = 2.0                 # m round the drone that the rock-overhead rule leaves alone\nMOUTH_M = 25.0 ')
src,n=re.subn(r"V_TOUCH = 0\.8 .*","V_TOUCH = 0.6              # m/s down onto the base (0.8 had touched down at 1.5 m/s once)",src); assert n==1
open("C:/work/cave-drone-sim/agents/team1_v6d.py","w",encoding="utf-8").write(src)
