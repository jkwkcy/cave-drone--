"""Build agents/team1_v6.py from the v5f candidate."""
src=open("C:/work/cave-drone-sim/runs/experiments/team1_v5f_candidate.py",encoding="utf-8").read()
def rep(a,b):
    global src
    assert src.count(a)==1,(src.count(a),a); src=src.replace(a,b)
rep('RETURN_ORDER = (','''BLOCKED_S = 1.5               # s held by rock on the breadcrumbs, sidestep included: next way home
STAGE_BACK_M = 15.0           # m flown on another way home before going back to the breadcrumbs
STAGE_BACK_N = 4              # ... at most this many times
LEAD_M = 1.5                  # m: no braking for a frontier that only marks the edge of the map
RETURN_ORDER = (''')
rep('''        self.sink_until = -1.0
''','''        self.sink_until = -1.0
        self.blocked_t = None           # since when rock has held us on the way home
        self.stage_pos = None           # where we left the breadcrumbs
        self.stage_backs = 0
''')
rep('''        slab = (np.abs(rel[:, 2]) < 0.45) &''','''        # low over the open base the ground itself is not a wall: it had pushed us off the spot
        low = -0.15 if self.mode == "home" and obs.gps is not None else -0.45
        slab = (rel[:, 2] > low) & (rel[:, 2] < 0.45) &''')
rep('''(along > 0) & (along < 2.0) &''','''(along > 0) & (along < min(2.0, 0.3 + 0.7 * sp0)) &''')
rep('''    def fly_to(self, pos, tgt, vmax):''','''    def fly_to(self, pos, tgt, vmax, lead=0.0):''')
rep('''            v[:2] = d[:2] / n * min(vmax, 0.2 + 0.8 * n)''','''            far = n + lead * min(1.0, n) * n / np.linalg.norm(d)
            v[:2] = d[:2] / n * min(vmax, 0.2 + 0.8 * far)''')
rep('''        return self.fly_to(pos, c, vmax), look, spin''','''        lead = LEAD_M if self.survivor is None and not near_t else 0.0
        return self.fly_to(pos, c, vmax, lead), look, spin''')
rep('''            v = self.safety(obs, pos, self.sidestep(pos, want))
''','''            v = self.safety(obs, pos, self.sidestep(pos, want))
            self.check_blocked(obs.t, pos, v)
        else:
            self.blocked_t = None
''')
rep('''    def check_stuck(self, t, pos, v):''','''    def check_blocked(self, t, pos, v):
        """Rock ahead and no open side: leave the breadcrumbs now, not after the 8 s check."""
        if np.linalg.norm(v[:2]) > 0.6 or RETURN_ORDER[self.return_stage % len(RETURN_ORDER)] != "crumbs":
            self.blocked_t = None
        elif self.blocked_t is None:
            self.blocked_t = t
        elif t - self.blocked_t > BLOCKED_S:
            self.blocked_t = None
            self.return_stage += 1
            self.path, self.next_plan_t = [], t
            self.return_ref = (t, pos.copy())

    def check_stuck(self, t, pos, v):''')
rep('''        stage = RETURN_ORDER[self.return_stage % len(RETURN_ORDER)]
        if stage ==''','''        stage = RETURN_ORDER[self.return_stage % len(RETURN_ORDER)]
        if stage == "crumbs":
            self.stage_pos = None
        elif self.stage_pos is None:
            self.stage_pos = pos.copy()
        elif self.stage_backs < STAGE_BACK_N and np.linalg.norm(pos - self.stage_pos) > STAGE_BACK_M:
            # past the bad spot: the breadcrumbs are the faster way again
            self.stage_backs += 1
            self.return_stage, self.stage_pos, stage = 0, None, "crumbs"
            self.path, self.next_plan_t = [], obs.t
        if stage ==''')
rep('V_MOUTH = 1.5 ','V_MOUTH = 2.2 ')
open("C:/work/cave-drone-sim/agents/team1_v6.py","w",encoding="utf-8").write(src)
