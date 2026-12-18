"""team1_v6c.py from v6b: no sideways term, higher run-in to the base, firmer last descent."""
import re
src=open("C:/work/cave-drone-sim/agents/team1_v6b.py",encoding="utf-8").read()
def rep(a,b):
    global src
    assert src.count(a)==1,(src.count(a),a); src=src.replace(a,b)
i=src.index("LATERAL = "); j=src.index("LEAD_M = "); src=src[:i]+src[j:]
i=src.index('        if stage == "crumbs" and len(self.path) > 1:\n'); j=src.index("        return self.fly_to(pos, c, self.vmax_ret)",i); src=src[:i]+src[j:]
assert "LATERAL" not in src
rep("PRE_H, PRE_DXY = 0.9, 8.0","PRE_H, PRE_DXY = 1.4, 8.0")
rep("1.2 * (rd - 0.25), V_TOUCH_LOW","1.2 * (rd - 0.1), V_TOUCH_LOW")
src,n=re.subn(r"V_TOUCH_LOW = 0\.25 .*","V_TOUCH_LOW = 0.4             # m/s down at the last: at 0.25 the ground effect kept us bouncing 3-5 s",src); assert n==1
open("C:/work/cave-drone-sim/agents/team1_v6c.py","w",encoding="utf-8").write(src)
