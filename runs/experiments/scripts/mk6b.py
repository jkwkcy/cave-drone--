"""team1_v6b.py from v6: crumbs frozen on the way home, weaker sideways pull, GPS average, softer touch."""
src=open("C:/work/cave-drone-sim/agents/team1_v6.py",encoding="utf-8").read()
def rep(a,b):
    global src
    assert src.count(a)==1,(src.count(a),a); src=src.replace(a,b)
rep('LEAD_M = 1.5 ','''LATERAL = 0.5                 # share of our sideways offset from the breadcrumbs left alone: the line
                              # is off by the odometry drift, and steering hard onto it hits the wall
LATERAL_MAX = 2.0             # m
LEAD_M = 1.5 ''')
rep('''        if np.linalg.norm(pos - self.crumbs[-1]) > 1.0:''','''        # not on the way home: linked to each other but, after drift, not to the way in, those
        # crumbs had led us 10 m back into the cave at every replan
        if self.mode != "return" and np.linalg.norm(pos - self.crumbs[-1]) > 1.0:''')
rep('''            self.gps_off = off if fresh else 0.95 * self.gps_off + 0.05 * off''','''            self.gps_n = 1 if fresh else self.gps_n + 1
            k = max(1.0 / self.gps_n, 0.01)       # plain average at first: GPS is off by 1-2 m
            self.gps_off = off if fresh else (1 - k) * self.gps_off + k * off''')
rep('''        self.gps_off = None  ''','''        self.gps_n = 0
        self.gps_off = None  ''')
rep('1.2 * (rd - 0.1), V_TOUCH_LOW','1.2 * (rd - 0.25), V_TOUCH_LOW')
rep('''        c = self.carrot(pos)
        return self.fly_to(pos, c, self.vmax_ret) if c is not None else np.zeros(3)''','''        c = self.carrot(pos)
        if c is None:
            return np.zeros(3)
        if stage == "crumbs" and len(self.path) > 1:
            p0 = np.asarray(self.path[0])
            u = (c - p0)[:2]
            n = np.linalg.norm(u)
            if n > 0.5:
                side = np.array([-u[1], u[0]]) / n
                dev = float(np.clip((pos - p0)[:2] @ side, -LATERAL_MAX, LATERAL_MAX))
                c = np.array([*(c[:2] + LATERAL * dev * side), c[2]])
        return self.fly_to(pos, c, self.vmax_ret)''')
open("C:/work/cave-drone-sim/agents/team1_v6b.py","w",encoding="utf-8").write(src)
