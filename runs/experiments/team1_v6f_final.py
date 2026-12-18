"""정광웅, 권순수 조 rescue agent: map the cave with LiDAR, find the survivor, come home and land.

    python -m cavesim.run --agent agents.정광웅_권순수 --map rescue_easy --drones 1 --lidar lite
    python -m cavesim.run --agent agents.정광웅_권순수 --map rescue_easy --drones 1 --lidar lite --target-error 20

Written from scratch on the student API (cavesim/api.py). It reads only `info` and `obs`: no
file under maps/, nothing inside cavesim/ beyond the api module.

How it works
------------
* Map (VoxelMap): a 0.5 m voxel grid of int8 log-odds in the odometry frame. Every MAP_EVERY
  ticks the LiDAR returns add "rock" evidence and some of the beams carve "free" evidence
  along the way, so single dust returns fade out again.
* Planning (plan): Dijkstra over known-free voxels only (6-connected, scipy), in a box around
  the drone. Voxels next to rock cost more, so paths keep to the middle of the passage.
  The goal is the cheapest of a free voxel near the goal point (cost = path length) and a
  frontier voxel, free next to unknown (cost = path length + W_FRONTIER x distance to the goal
  point). Near the cave mouth a voxel only counts as free with rock mapped above it, so the
  plan cannot lead over the cave; the 2 m round the drone are always allowed (HERE_M).
* Flight (fly_to, safety): follow a carrot CARROT_M ahead on the path, horizontal and vertical
  speed limited separately. The safety filter on the current scan caps the speed towards any
  rock closer than a few metres, keeps off floor and ceiling (the ceiling effect pulls the
  drone up from ~0.8 m), and caps the sink rate by the floor on the line ahead.
* Mission (step): approach -> explore -> (search) -> return -> home -> landing.
    - approach: GPS route from the base to the cave entrance (info["entrance_route"]).
    - explore: plan towards the survivor every REPLAN_S; once the detector sees it, aim at the
      detected position. With a target error, search the ball around the hint, turning so
      the +-60 deg detector sweeps it. Rescued: within RESCUE_D of it for RESCUE_HOLD_S.
    - return: back along our own breadcrumbs (crumb_path), which share the odometry drift of
      the way in. When rock holds us (BLOCKED_S) or progress stalls, try the next way home in
      RETURN_ORDER (explore towards the entrance, the whole map, straight), and go back to the
      breadcrumbs STAGE_BACK_M past the bad spot. A sidestep slides round bends.
    - home: out of the cave, GPS gives the base in the drifted odometry frame; fly there, sink
      to PRE_H by the rangefinder, come down holding the spot and give the land command just
      before touchdown (after it, nothing holds the drone against the ground turbulence).
    - turn back early if the time or battery left would not cover the way home (need_to_turn_back).

Credits
-------
Ideas from the student guide (docs/student_guide.md, sec. 5): log-odds map against rotor dust,
frontier exploration, breadcrumbs for the way back, landing by GPS once out of the cave.
Ideas from reading the description of the demo agent vDEMO (agents/planner.py, top docstring;
no code taken from it): keep a distance from the ceiling because of the ceiling effect, never
plan through unknown space, and follow a carrot ahead on the path.

Results (runs/experiments/README.md, sec. 58): seeds 0-9 with no target error 10/10, mean lap 318.1 s
(median 315.9 s); seeds 0-4 with --target-error 20 5/5, median 344.9 s.
"""
import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import dijkstra
from scipy.spatial import cKDTree

from cavesim.api import Agent, Command, body_to_odom

RES = 0.5                  # m, voxel size
HIT, MISS = 6, -2          # log-odds steps (int8 grid, 0 = never observed)
L_MIN, L_MAX = -30, 40
OCC_TH = 3                 # log-odds above this = rock
FREE_TH = -1               # log-odds at or below this = free
CARVE_STEP = 0.5           # m between free samples along a beam
CARVE_MAX = 6.0            # m, carve no further along a beam
CARVE_NOHIT = 3.0          # m carved along a beam with no return
CARVE_EVERY = 6            # carve one beam in this many (fewer beams = lighter map update)
MAP_EVERY = 2              # integrate the scan into the map every this many ticks
W_FRONTIER = 3.0           # weight of the distance-to-goal term at a frontier
VISITED_R = 3.0            # m, no frontier this close to where we have flown
NEAR_ROCK_GOAL = 10.0      # extra score for a frontier touching rock
SEARCH_MARGIN = 6.0        # m beyond the target error that the survivor search covers
SEARCH_COVER_R = 4.0       # m: a spot this close to where we flew counts as searched
V_SEARCH = 1.0             # m/s while turning round to sweep the detector
HERE_M = 2.0                 # m round the drone that the rock-overhead rule leaves alone
MOUTH_M = 25.0             # m around the staging box where free space needs rock overhead

V_CRUISE = 3.0             # m/s on open path (the airframe's limit; 2.8 had been ~10 s slower a lap)
V_RETURN = 2.8             # m/s on the way home: at 3.0 one return lost its way for 2 min (challenge seed 3)
V_APPROACH = 2.0           # m/s near the target before the survivor is close
NEAR_SURVIVOR_M = 4.0      # m from the seen survivor where we slow to V_NEAR
V_NEAR = 1.2               # m/s close to the goal
V_CLIMB = 1.5              # m/s up or down (the airframe's limit)
VZ_GAIN = 2.0              # m/s of climb per m of height to the carrot (1.2 climbed the shaft at 0.7 m/s)
VZ_GAIN_RETURN = 1.2       # ... on the way home
V_OUTSIDE = 2.5            # m/s outside the cave: base to entrance and the final approach
CARROT_M = 3.5             # m ahead on the path; fly_to slows to 0.2 + 0.8 * distance, so a
                           # 2 m carrot had capped every leg at 1.8 m/s
SAFE_D = 0.6               # m, keep at least this far (horizontal) from rock
SAFE_GAIN = 1.0            # allowed approach speed per metre beyond SAFE_D
FLOOR_MIN, CEIL_MIN = 0.9, 1.3    # m; the ceiling effect sucks the drone up from ~0.8 m

REPLAN_S = 0.5             # s between replans while exploring (1.5 s had us stop at every goal up the shaft)
RETURN_REPLAN_S = 8.0      # s between (whole-map) replans on the way back
PLAN_WINDOW = 40.0         # m, half size of the planning box while exploring
STUCK_S = 5.0              # s with almost no progress = stuck
PROGRESS_S, PROGRESS_M = 20.0, 3.0   # ... or less than this many m gained in this many s
CRUMB_LINK = 1.5           # m: breadcrumbs this close are linked for the way home
OPEN_ABOVE_M = 27.0        # m: no sinking while exploring unless rock is mapped this close above
                           # (the course needs rock within 30 m above; 3 m kept for drift)
SIDESTEP_CLEAR = 2.0       # m open ahead for a sidestep direction
V_SIDESTEP = 1.5           # m/s
RETURN_PROGRESS_S, RETURN_PROGRESS_M = 8.0, 2.0   # on the way home: less than this = stuck
BLOCKED_S = 1.5               # s held by rock on the breadcrumbs, sidestep included: next way home
STAGE_BACK_M = 15.0           # m flown on another way home before going back to the breadcrumbs
STAGE_BACK_N = 4              # ... at most this many times
LEAD_M = 1.5                  # m: no braking for a frontier that only marks the edge of the map
RETURN_ORDER = ("crumbs", "explore", "map", "straight")
HOME_XY = 3.0              # m (horizontal) from the entrance counts as out of the cave
V_MOUTH = 2.2              # m/s from the entrance to the base until GPS comes back
TOUCH_H = 0.15             # m above the ground: give the land command here, about to touch.
                           # From 0.35 m the ground effect had bounced us 10 s, 3.2 m off the base
V_TOUCH = 0.6              # m/s down onto the base (0.8 had touched down at 1.5 m/s once)
V_TOUCH_LOW = 0.4             # m/s down at the last: at 0.25 the ground effect kept us bouncing 3-5 s
V_TOUCH_XY = 0.5           # m/s at most sideways meanwhile
PRE_H, PRE_DXY = 1.4, 8.0  # m above ground (rangefinder) we sink to within PRE_DXY m of the base
FLOOR_HOME = 0.4           # m floor clearance kept over the open base area
TOUCH_MAX_S = 8.0          # s: land anyway if the rangefinder never reads that low
HOME_V = 1.2               # m/s counted on for the way home (it flies ~1.7 m/s, so this is margin)
HOME_MARGIN_S = 60.0       # s on top for detours, the final approach and landing
BATTERY_FACTOR = 1.3       # battery drains up to 1.3x the hover rate at full speed
RESCUE_D = 2.5             # m to the detected survivor that counts as reached (the sim counts 3 m)
RESCUE_HOLD_S = 0.3        # s seen that close before we turn back


def _offsets(r):
    """Integer voxel offsets within radius r (voxels), excluding the origin."""
    n = int(np.ceil(r))
    g = np.mgrid[-n:n + 1, -n:n + 1, -n:n + 1].reshape(3, -1).T
    d = np.linalg.norm(g, axis=1)
    return g[(d > 0) & (d <= r + 1e-9)]


OFF6 = np.array([[1, 0, 0], [-1, 0, 0], [0, 1, 0], [0, -1, 0], [0, 0, 1], [0, 0, -1]])
OFF_NEAR1 = _offsets(np.sqrt(3))      # touching rock (26-neighbourhood)
OFF_NEAR2 = _offsets(2.0)             # within about 1 m of rock
OFF_SELF = _offsets(1.2)              # around the drone: free by definition


def _wrap(a):
    return (a + np.pi) % (2 * np.pi) - np.pi


class VoxelMap:
    """Dense int8 log-odds grid over a box fixed at start (base, target and a margin)."""

    def __init__(self, lo, hi):
        self.lo = np.floor(np.asarray(lo, float) / RES) * RES
        self.shape = tuple((np.ceil((np.asarray(hi) - self.lo) / RES) + 1).astype(int))
        self.L = np.zeros(self.shape, np.int8)
        self.flat = self.L.reshape(-1)
        self.strides = np.array([self.shape[1] * self.shape[2], self.shape[2], 1], np.int64)
        self.seen_lo = np.array(self.shape) // 2       # bounding box of observed voxels
        self.seen_hi = np.array(self.shape) // 2

    def ijk(self, pts):
        return np.floor((np.asarray(pts) - self.lo) / RES).astype(np.int64)

    def inside(self, ijk):
        return np.all((ijk >= 0) & (ijk < np.array(self.shape)), axis=-1)

    def center(self, ijk):
        return self.lo + (np.asarray(ijk) + 0.5) * RES

    def value(self, pts):
        ijk = self.ijk(pts)
        ok = self.inside(ijk)
        out = np.zeros(len(ijk), np.int8)
        out[ok] = self.flat[ijk[ok] @ self.strides]
        return out

    def _add(self, ijk, step):
        ijk = ijk[self.inside(ijk)]
        if not len(ijk):
            return np.zeros(0, np.int64)
        f = np.unique(ijk @ self.strides)
        v = np.clip(self.flat[f].astype(np.int16) + step, L_MIN, L_MAX)
        v[v == 0] = np.sign(step)                      # 0 is reserved for "never observed"
        self.flat[f] = v.astype(np.int8)
        self.seen_lo = np.minimum(self.seen_lo, ijk.min(0))
        self.seen_hi = np.maximum(self.seen_hi, ijk.max(0) + 1)
        return f

    def integrate(self, hits, free):
        """One scan: each voxel moves at most one step per tick, hit voxels are not carved."""
        hit_f = self._add(self.ijk(hits), HIT) if len(hits) else np.zeros(0, np.int64)
        fijk = self.ijk(free)
        fijk = fijk[self.inside(fijk)]
        if len(fijk) and len(hit_f):
            fijk = fijk[~np.isin(fijk @ self.strides, hit_f)]
        if len(fijk):
            self._add(fijk, MISS)


class TeamAgent(Agent):
    def __init__(self, drone_id, n_drones, info):
        super().__init__(drone_id, n_drones, info)
        self.base = np.array(info["base"], float)
        self.target_hint = np.array(info["target"] if info.get("target") is not None else self.base, float)
        self.target_err = float(info.get("target_error_m") or 0.0)
        route = info.get("entrance_route") or ([info["entrance"]] if info.get("entrance") else [])
        self.route = [np.array(p, float) for p in route]
        box = info.get("staging_box")
        self.staging = None if box is None else np.array(box, float)
        self.mount = np.array(info.get("lidar_mount", [0, 0, 0]), float)
        self.vmax_xy = min(V_CRUISE, info["max_speed_xy"])
        self.vmax_ret = min(V_RETURN, info["max_speed_xy"])
        self.vmax_z = min(V_CLIMB, info["max_speed_z"])
        self.time_limit = float(info.get("mission_time_s", 600.0))
        self.endurance = float(info.get("hover_endurance_s", self.time_limit))   # battery 1 -> 0 hovering
        self.home_len, self.home_check_t = 0.0, 0.0

        margin_xy, margin_z = 70.0, 35.0
        lo = np.minimum(self.base, self.target_hint) - [margin_xy, margin_xy, margin_z]
        hi = np.maximum(self.base, self.target_hint) + [margin_xy, margin_xy, margin_z]
        self.map = VoxelMap(lo, hi)

        self.mode = "approach"          # approach -> explore -> (search) -> return -> home -> landed
        self.route_i = 0
        self.survivor = None            # odom estimate from the detector
        self.survivor_n = 0
        self.last_seen_t = -1e9
        self.rescued_t = None
        self.gps_n = 0
        self.gps_off = None             # gps - odom, filtered
        self.last_gps_t = -1e9
        self.path = []
        self.goal = None
        self.banned = []                # goals that got us stuck
        self.next_plan_t = 0.0
        self.crumbs = [self.base.copy()]
        self.stuck_ref = (0.0, self.base.copy())
        self.searched = False
        self.scan_odom = np.zeros((0, 3))
        self.n_scans = 0
        self.return_stage = 0           # index into RETURN_ORDER
        self.progress_ref = (0.0, self.base.copy())
        self.return_ref = (0.0, self.base.copy())
        self.sink_until = -1.0
        self.blocked_t = None           # since when rock has held us on the way home
        self.stage_pos = None           # where we left the breadcrumbs
        self.stage_backs = 0
        self.touchdown_t = None         # time we started down onto the base
        self.last_rd = np.inf           # last finite rangefinder reading while touching down
        self.plan_fail = ""             # why the last plan came back empty (shown in the viewer)

    # ------------------------------------------------------------------ mapping
    def update_map(self, obs):
        R_pts = obs.lidar
        if len(R_pts):
            rng = np.linalg.norm(R_pts - self.mount, axis=1)
            R_pts = R_pts[rng > 0.5]
        hits = body_to_odom(obs, R_pts) if len(R_pts) else np.zeros((0, 3))
        self.scan_odom = hits                     # the safety filter uses every scan
        self.n_scans += 1
        if self.n_scans % MAP_EVERY:
            return
        origin = body_to_odom(obs, self.mount[None])[0]

        ends = hits[::CARVE_EVERY]
        d = ends - origin
        L = np.linalg.norm(d, axis=1)
        keep = L > 0.6
        d, L = d[keep], L[keep]
        u = d / L[:, None]
        Lc = np.minimum(L - 0.4, CARVE_MAX)
        # beams with no return: carve a short way (only those below the prop line)
        dirs, rr = obs.lidar_dirs, obs.lidar_ranges
        if dirs is not None and len(dirs):
            miss = ~np.isfinite(rr) & (dirs[:, 2] < 0.45)
            mdirs = dirs[miss][::CARVE_EVERY]
            if len(mdirs):
                mu = mdirs @ np.asarray(self._rot(obs)).T
                u = np.vstack([u, mu])
                Lc = np.concatenate([Lc, np.full(len(mu), CARVE_NOHIT)])
        free = np.zeros((0, 3))
        if len(Lc):
            t = np.arange(0.0, CARVE_MAX, CARVE_STEP)
            m = t[None, :] < Lc[:, None]
            free = (origin[None, None, :] + u[:, None, :] * t[None, :, None])[m]
        selfv = self.map.center(self.map.ijk(obs.pos[None])[0] + OFF_SELF)
        free = np.vstack([free, selfv, obs.pos[None]])
        self.map.integrate(hits, free)

    @staticmethod
    def _rot(obs):
        from cavesim.api import body_rotation
        return body_rotation(obs.roll, obs.pitch, obs.yaw)

    # ------------------------------------------------------------------ planning
    def plan(self, pos, goal, goal_r, frontier, window=None, cover=None):
        """Dijkstra over known-free voxels from pos; returns a path (list of points) or [].
        window: half size in metres of the box around the drone to plan in (None = whole map).
        cover: (centre, radius) of a ball to search through spot by spot, or None."""
        M = self.map
        lo = np.maximum(M.seen_lo - 2, 0)
        hi = np.minimum(M.seen_hi + 2, np.array(M.shape))
        if window is not None:
            c = M.ijk(pos[None])[0]
            half = (np.array([window, window, window / 2]) / RES).astype(int)
            lo, hi = np.maximum(lo, c - half), np.minimum(hi, c + half)
        sub = M.L[lo[0]:hi[0], lo[1]:hi[1], lo[2]:hi[2]]
        P = np.pad(sub, 2)                      # padding reads as unknown
        shp = np.array(P.shape)
        st = np.array([shp[1] * shp[2], shp[2], 1], np.int64)
        Pf = P.reshape(-1)
        occ = Pf > OCC_TH
        freem = Pf <= FREE_TH
        base_ijk = lo - 2                       # padded index 0 == global index lo-2

        if self.staging is not None and self.mode != "approach":
            # outside the staging box the course is the cave: there must be rock overhead.
            # Only near the mouth, where open sky is close: deep inside, a shaft's ceiling sits
            # in the LiDAR's blind cone straight up, and the rule would cut the shaft out.
            occ3 = occ.reshape(shp)
            above = np.flip(np.maximum.accumulate(np.flip(occ3, 2), 2), 2).reshape(-1)
            g_lo = M.ijk(self.staging[0]) - base_ijk
            g_hi = M.ijk(self.staging[1]) - base_ijk
            inbox = np.zeros(shp, bool)
            a, b = np.clip(g_lo, 0, shp), np.clip(g_hi + 1, 0, shp)
            inbox[a[0]:b[0], a[1]:b[1], a[2]:b[2]] = True
            m = int(MOUTH_M / RES)
            near = np.zeros(shp, bool)
            a2, b2 = np.clip(g_lo - m, 0, shp), np.clip(g_hi + 1 + m, 0, shp)
            near[a2[0]:b2[0], a2[1]:b2[1], :] = True
            # where we are is in the course, seen ceiling or not: the LiDAR never sees straight up,
            # and with every voxel round us cut out (and no sinking without rock overhead) we had
            # hovered in one spot for 500 s
            ci = M.ijk(pos[None])[0] - base_ijk
            r = int(HERE_M / RES)
            here = np.zeros(shp, bool)
            a3, b3 = np.clip(ci - r, 0, shp), np.clip(ci + r + 1, 0, shp)
            here[a3[0]:b3[0], a3[1]:b3[1], a3[2]:b3[2]] = True
            freem &= inbox.reshape(-1) | above | ~near.reshape(-1) | here.reshape(-1)

        fidx = np.flatnonzero(freem)
        if len(fidx) < 2:
            return []
        n = len(fidx)
        near1 = np.zeros(n, bool)
        for o in OFF_NEAR1 @ st:
            near1 |= occ[np.clip(fidx + o, 0, len(Pf) - 1)]
        near2 = np.zeros(n, bool)
        for o in OFF_NEAR2 @ st:
            near2 |= occ[np.clip(fidx + o, 0, len(Pf) - 1)]
        cost = 1.0 + 5.0 * near1 + 1.5 * near2

        rows, cols, w = [], [], []
        for o in (st[0], st[1], st[2]):
            nb = fidx + o
            j = np.searchsorted(fidx, nb)
            j = np.clip(j, 0, n - 1)
            ok = fidx[j] == nb
            a = np.flatnonzero(ok)
            rows.append(a)
            cols.append(j[ok])
            w.append(RES * 0.5 * (cost[a] + cost[j[ok]]))
        rows, cols, w = np.concatenate(rows), np.concatenate(cols), np.concatenate(w)
        G = coo_matrix((w, (rows, cols)), shape=(n, n)).tocsr()

        ijk_all = np.stack(np.unravel_index(fidx, tuple(shp)), 1) + base_ijk
        pts = M.center(ijk_all)

        # start: free voxel nearest the drone
        d0 = np.linalg.norm(pts - pos, axis=1)
        s = int(np.argmin(d0))
        if d0[s] > 3.0:
            self.plan_fail = f"no free voxel within 3 m (nearest {d0[s]:.1f} m)"
            return []
        dist, pred = dijkstra(G, directed=False, indices=s, return_predecessors=True)

        score = np.full(n, np.inf)
        dg = np.linalg.norm(pts - goal, axis=1)
        near_goal = dg <= goal_r
        score[near_goal] = dist[near_goal]
        if frontier:
            unk = np.zeros(n, bool)
            for o in OFF6 @ st:
                unk |= Pf[np.clip(fidx + o, 0, len(Pf) - 1)] == 0
            n_front = int(np.sum(unk & np.isfinite(dist)))
            # the LiDAR (+-45 deg) never sees straight up or down, so those cones stay unknown
            # right next to the drone and would pin it in place: nothing new is left to see
            # close to where we have flown. Frontiers higher up a tall chamber stay, so it climbs.
            unk &= cKDTree(np.asarray(self.crumbs)).query(pts, distance_upper_bound=VISITED_R)[0] > VISITED_R
            if self.staging is not None and self.mode != "approach":
                lo_b, hi_b = self.staging
                in_stage = np.all((pts >= lo_b) & (pts <= hi_b), axis=1)
                unk &= ~in_stage
            for b in self.banned:
                unk &= np.linalg.norm(pts - b, axis=1) > 2.5
            unk &= d0 > 1.0
            # a goal touching rock can pin us to the wall or ceiling, so it costs extra; but up a
            # shaft the only frontier there is lies along the walls (the LiDAR's 45 deg edge)
            fs = dist[unk] + W_FRONTIER * dg[unk] + NEAR_ROCK_GOAL * near1[unk]
            score[unk] = np.minimum(score[unk], fs)
        if cover is not None:
            # survivor search: the nearest reachable spot inside the search ball that we have
            # not flown near yet, so the turning detector sweeps the whole ball in turn
            c, r = cover
            todo = (np.linalg.norm(pts - c, axis=1) < r) & (d0 > 1.0) & ~near1
            todo &= cKDTree(np.asarray(self.crumbs)).query(
                pts, distance_upper_bound=SEARCH_COVER_R)[0] > SEARCH_COVER_R
            for b in self.banned:
                todo &= np.linalg.norm(pts - b, axis=1) > 2.5
            score[todo] = np.minimum(score[todo], dist[todo])
        score[~np.isfinite(dist)] = np.inf
        k = int(np.argmin(score))
        if not np.isfinite(score[k]):
            self.plan_fail = (f"no goal: {int(np.isfinite(dist).sum())} reachable voxels, "
                              + (f"{n_front} frontier before filters" if frontier else "goal not reachable"))
            return []
        self.plan_fail = ""
        # hysteresis: keep the previous goal unless clearly worse
        if self.goal is not None:
            dprev = np.linalg.norm(pts - self.goal, axis=1)
            kp = int(np.argmin(dprev))
            if dprev[kp] < 1.0 and np.isfinite(score[kp]) and score[kp] <= score[k] * 1.05 + 1.0:
                k = kp
        path = []
        c = k
        while c >= 0 and c != s:
            path.append(pts[c])
            c = pred[c]
        path.append(pts[s])
        path.reverse()
        self.goal = pts[k]
        return path

    # ------------------------------------------------------------------ flight
    def carrot(self, pos, look=CARROT_M):
        if not self.path:
            return None
        P = np.asarray(self.path)
        i = int(np.argmin(np.linalg.norm(P - pos, axis=1)))
        self.path = self.path[i:]
        acc, prev = 0.0, P[i]
        for q in P[i + 1:]:
            acc += np.linalg.norm(q - prev)
            prev = q
            if acc >= look:
                return q
        return P[-1]

    def safety(self, obs, pos, v):
        """Cap the velocity towards nearby rock, keep off floor and ceiling.
        Current scan only: after a long flight the odometry has drifted metres away from the
        map built on the way in, and old map rock would show up as walls in open passage."""
        pts = self.scan_odom
        if not len(pts):
            return v
        rel = pts - pos
        dxy = np.linalg.norm(rel[:, :2], axis=1)
        v = v.copy()
        # low over the open base the ground itself is not a wall: it had pushed us off the spot
        low = -0.15 if self.mode == "home" and obs.gps is not None else -0.45
        slab = (rel[:, 2] > low) & (rel[:, 2] < 0.45) & (dxy < 3.5) & (dxy > 0.05)
        if slab.any():
            r, d = rel[slab], dxy[slab]
            order = np.argsort(d)[:80]
            for _ in range(2):
                for idx in order:
                    uu = r[idx, :2] / d[idx]
                    allow = SAFE_GAIN * (d[idx] - SAFE_D)
                    if d[idx] < SAFE_D:
                        allow = -0.6 * (SAFE_D - d[idx]) / SAFE_D - 0.1
                    vu = v[:2] @ uu
                    if vu > allow:
                        v[:2] -= (vu - allow) * uu
        col = dxy < 0.7
        up = rel[col & (rel[:, 2] > 0), 2]
        dn = -rel[col & (rel[:, 2] < 0), 2]
        up_d = up.min() if len(up) else np.inf
        dn_d = min(dn.min() if len(dn) else np.inf, obs.range_down if np.isfinite(obs.range_down) else np.inf)
        # the floor ahead too: flying 2.5 m/s level while sinking 1.5 m/s we had driven into a
        # rising floor at 1.85 m/s (2 m/s is a crash); the column straight down missed it
        # (only to cap the sink rate: side walls ahead show up here too, so no push upwards)
        dn_ahead = dn_d
        sp0 = np.linalg.norm(v[:2])
        if sp0 > 0.5:
            u = v[:2] / sp0
            along = rel[:, :2] @ u
            side = np.abs(rel[:, :2] @ np.array([-u[1], u[0]]))
            # on the line we fly along only: within 1.5 m to the side the passage walls had
            # counted as floor and held every descent to 0.3 m/s (40-70 s lost per lap)
            ahead = (along > 0) & (along < min(2.0, 0.3 + 0.7 * sp0)) & (side < 0.5) & (rel[:, 2] < -0.2)
            if ahead.any():
                dn_ahead = min(dn_d, -rel[ahead, 2].max())
        floor_min = FLOOR_HOME if (self.mode == "home" and obs.gps is not None) else FLOOR_MIN
        if self.touchdown_t is not None:
            pass        # coming down onto the open base: the hold-the-middle rule had kept us
                        # hovering 0.7 m up for 8 s
        elif up_d < CEIL_MIN + 0.6 and dn_d < floor_min + 0.6:
            v[2] = np.clip(0.8 * (up_d - dn_d) / 2, -0.4, 0.4)      # tight: hold the middle
        else:
            if up_d < CEIL_MIN + 0.8:
                v[2] = min(v[2], 0.8 * (up_d - CEIL_MIN) - 0.1)
            if dn_d < floor_min + 0.4 and self.touchdown_t is None:
                v[2] = max(v[2], 0.8 * (floor_min - dn_d) + 0.1)
            elif self.touchdown_t is None and v[2] < 0:     # sink no faster than we can stop
                v[2] = max(v[2], -max(0.3, 0.8 * (dn_ahead - floor_min)))
        if self.mode in ("explore", "search") and v[2] < 0 and not self.rock_above(pos):
            # the course is where rock lies within 30 m above and below: low under a tall shaft
            # whose top we have not seen yet we had been ruled out of the course
            v[2] = 0.0
        sp = np.linalg.norm(v[:2])
        cap = self.vmax_ret if self.mode == "return" else self.vmax_xy
        if sp > cap:
            v[:2] *= cap / sp
        v[2] = np.clip(v[2], -self.vmax_z, self.vmax_z)
        return v

    def rock_above(self, pos, h=None):
        """Rock in our map within h m straight above (a column 1 m across)."""
        h = OPEN_ABOVE_M if h is None else h
        z = np.arange(0.5, h, RES)
        col = np.array([[dx, dy] for dx in (-0.5, 0.0, 0.5) for dy in (-0.5, 0.0, 0.5)])
        pts = np.concatenate([np.column_stack([np.full(len(z), pos[0] + dx), np.full(len(z), pos[1] + dy),
                                               pos[2] + z]) for dx, dy in col])
        return bool(np.any(self.map.value(pts) > OCC_TH))

    def sidestep(self, pos, want):
        """The way home runs into rock (the breadcrumbs were laid with less odometry drift than
        we have now, so at a bend they point into the wall): take the open direction, in the
        current scan, closest to where we want to go. Without this we had pressed against a
        bend for 25 s before the stuck check gave up on the breadcrumbs."""
        rel = self.scan_odom - pos
        rel = rel[np.abs(rel[:, 2]) < 0.6][:, :2]
        w = want[:2] / np.linalg.norm(want[:2])
        best, best_u = -np.inf, None
        for a in np.linspace(-np.pi, np.pi, 24, endpoint=False):
            u = np.array([np.cos(a), np.sin(a)])
            if u @ w < 0.0:                       # never back the way we came
                continue
            along = rel @ u
            across = np.abs(rel @ np.array([-u[1], u[0]]))
            hit = (along > 0) & (across < SAFE_D + 0.3)
            clear = along[hit].min() if hit.any() else np.inf
            if clear > SIDESTEP_CLEAR and u @ w > best:
                best, best_u = u @ w, u
        if best_u is None:
            return want
        out = want.copy()
        out[:2] = best_u * V_SIDESTEP
        return out

    def fly_to(self, pos, tgt, vmax, lead=0.0):
        """Horizontal and vertical speed are limited separately (3 and 1.5 m/s), so set them
        separately too: one 3-D direction scaled to vmax had cut the horizontal speed on every
        climb or descent."""
        d = tgt - pos
        v = np.zeros(3)
        n = np.linalg.norm(d[:2])
        if n > 1e-6:
            far = n + lead * min(1.0, n) * n / np.linalg.norm(d)
            v[:2] = d[:2] / n * min(vmax, 0.2 + 0.8 * far)
        gain = VZ_GAIN_RETURN if self.mode == "return" else VZ_GAIN
        v[2] = np.clip(gain * d[2], -self.vmax_z, self.vmax_z)
        return v

    def yaw_cmd(self, obs, v, look_at=None, spin=False):
        if spin:
            return 0.7
        if look_at is not None:
            dd = look_at - obs.pos
            want = np.arctan2(dd[1], dd[0])
        elif np.linalg.norm(v[:2]) > 0.3:
            want = np.arctan2(v[1], v[0])
        else:
            return 0.0
        return float(np.clip(1.5 * _wrap(want - obs.yaw), -1.0, 1.0))

    # ------------------------------------------------------------------ main loop
    def step(self, obs):
        if obs.landed:
            self.mode = "landed"
            return Command()
        pos = np.asarray(obs.pos, float)
        if obs.gps is not None:
            off = np.asarray(obs.gps) - pos
            # coming out of the cave the odometry may have drifted metres: take the new offset
            # at once instead of filtering towards it, or we land where the base used to be
            fresh = self.gps_off is None or obs.t - self.last_gps_t > 1.0
            self.gps_n = 1 if fresh else self.gps_n + 1
            k = max(1.0 / self.gps_n, 0.01)       # plain average at first: GPS is off by 1-2 m
            self.gps_off = off if fresh else (1 - k) * self.gps_off + k * off
            self.last_gps_t = obs.t
        self.update_map(obs)
        # not on the way home: linked to each other but, after drift, not to the way in, those
        # crumbs had led us 10 m back into the cave at every replan
        if self.mode != "return" and np.linalg.norm(pos - self.crumbs[-1]) > 1.0:
            self.crumbs.append(pos.copy())
        self.see_survivor(obs)

        if self.mode in ("explore", "search") and self.need_to_turn_back(obs):
            self.start_return(obs.t)

        v, look, spin = np.zeros(3), None, False
        if self.mode == "approach":
            v = self.do_approach(pos)
        elif self.mode in ("explore", "search"):
            v, look, spin = self.do_explore(obs, pos)
        elif self.mode == "return":
            v = self.do_return(obs, pos)
        elif self.mode == "home":
            v, land = self.do_home(obs, pos)
            if land:
                self.mode = "landing"
                return Command(land=True)
        elif self.mode == "landing":
            return Command(land=True)

        self.check_stuck(obs.t, pos, v)
        want = v
        v = self.safety(obs, pos, v)
        if self.mode == "return" and np.linalg.norm(want[:2]) > 1.0                 and np.linalg.norm(v[:2]) < 0.4 * np.linalg.norm(want[:2]):
            v = self.safety(obs, pos, self.sidestep(pos, want))
            self.check_blocked(obs.t, pos, v)
        else:
            self.blocked_t = None
        return Command(vel=v, yaw_rate=self.yaw_cmd(obs, v, look, spin))

    def see_survivor(self, obs):
        for det in obs.detections:
            if det.type != "survivor":
                continue
            p = body_to_odom(obs, np.asarray(det.rel_pos)[None])[0]
            if self.survivor is None or np.linalg.norm(p - self.survivor) > 4.0:
                self.survivor, self.survivor_n = p, 1
            else:
                self.survivor_n += 1
                k = 1.0 / min(self.survivor_n, 20)
                self.survivor = (1 - k) * self.survivor + k * p
            self.last_seen_t = obs.t
            dist = np.linalg.norm(det.rel_pos)
            if self.mode in ("explore", "search") and dist < RESCUE_D:
                if self.rescued_t is None:
                    self.rescued_t = obs.t
                elif obs.t - self.rescued_t > RESCUE_HOLD_S:
                    self.start_return(obs.t)

    def need_to_turn_back(self, obs):
        if obs.t >= self.home_check_t:              # length of the shortest way back over the crumbs
            p = np.asarray(self.crumb_path(np.asarray(obs.pos, float), self.route[-1] if self.route else self.base))
            self.home_len = float(np.sum(np.linalg.norm(np.diff(p, axis=0), axis=1)))
            self.home_check_t = obs.t + 5.0
        need = self.home_len / HOME_V + HOME_MARGIN_S
        left_t = self.time_limit - obs.t
        left_b = obs.battery * self.endurance / BATTERY_FACTOR
        return min(left_t, left_b) < need

    def start_return(self, t):
        self.mode = "return"
        self.goal, self.path, self.banned = None, [], []
        self.next_plan_t = t
        self.return_ref = (t, self.crumbs[-1].copy())

    def do_approach(self, pos):
        if self.route_i >= len(self.route):
            self.mode = "explore"
            return np.zeros(3)
        tgt = self.route[self.route_i]
        if np.linalg.norm(tgt - pos) < 1.5:
            self.route_i += 1
        return self.fly_to(pos, tgt, V_OUTSIDE)

    def do_explore(self, obs, pos):
        if self.survivor is not None:
            goal, goal_r = self.survivor + [0, 0, 0.6], 1.2
        else:
            goal, goal_r = self.target_hint + [0, 0, 1.0], 1.5
            # nothing seen at the hint: search around it. With a target error the hint may lie
            # in rock, so the search starts as soon as we are within the error of it.
            reach = self.target_err + SEARCH_MARGIN if self.target_err > 0 else 2.5
            if not self.searched and np.linalg.norm(pos - goal) < reach:
                self.searched = True
                self.mode = "search"
            if self.searched:
                goal_r = 0.0
        cover = None
        if self.survivor is None and self.searched and self.target_err > 0:
            cover = (self.target_hint, self.target_err + SEARCH_MARGIN)
        if obs.t >= self.next_plan_t:
            self.path = self.plan(pos, goal, goal_r, frontier=True, window=PLAN_WINDOW, cover=cover)
            if not self.path:                     # nothing open nearby: look at the whole map
                self.path = self.plan(pos, goal, goal_r, frontier=True, cover=cover)
            self.next_plan_t = obs.t + REPLAN_S
        near_t = np.linalg.norm(pos - self.target_hint) < max(8.0, self.target_err + SEARCH_MARGIN)
        # the detector only sees +-60 deg ahead: while searching, turn round so it sweeps
        spin = self.mode == "search" and self.survivor is None and near_t
        look = None
        if self.survivor is not None:
            look = self.survivor
        elif near_t and not spin:
            look = self.target_hint
        c = self.carrot(pos)
        if c is None:                             # no way on from here: give up this goal,
            if self.goal is not None:             # sink a little off the ceiling and look round
                self.banned.append(self.goal.copy())
                self.goal = None
                self.sink_until = obs.t + 2.0
            self.next_plan_t = min(self.next_plan_t, obs.t + 0.5)
            vz = -0.3 if obs.t < self.sink_until else 0.0
            return np.array([0.0, 0.0, vz]), look, True
        if self.survivor is not None:             # slow only for the last metres
            vmax = V_NEAR if np.linalg.norm(pos - self.survivor) < NEAR_SURVIVOR_M else V_APPROACH
        else:
            vmax = V_APPROACH if near_t else self.vmax_xy
        if spin:
            vmax = min(vmax, V_SEARCH)
        lead = LEAD_M if self.survivor is None and not near_t else 0.0
        return self.fly_to(pos, c, vmax, lead), look, spin

    def do_return(self, obs, pos):
        goal = self.route[-1] if self.route else self.base
        # horizontal distance only: the height estimate drifts too (2-3 m by the time we are
        # back), and a goal under the floor had kept us hovering in the cave mouth for 40 s
        if np.linalg.norm((pos - goal)[:2]) < HOME_XY or (obs.gps is not None and self.in_staging(pos)):
            self.mode = "home"
            return np.zeros(3)
        # each time we get stuck, try the next way home. The whole-map plan comes late: on a
        # map drifted by metres it had sent us 20 m back into the cave and cost 120 s
        stage = RETURN_ORDER[self.return_stage % len(RETURN_ORDER)]
        if stage == "crumbs":
            self.stage_pos = None
        elif self.stage_pos is None:
            self.stage_pos = pos.copy()
        elif self.stage_backs < STAGE_BACK_N and np.linalg.norm(pos - self.stage_pos) > STAGE_BACK_M:
            # past the bad spot: the breadcrumbs are the faster way again
            self.stage_backs += 1
            self.return_stage, self.stage_pos, stage = 0, None, "crumbs"
            self.path, self.next_plan_t = [], obs.t
        if stage == "straight":                   # head straight for the entrance, slowly:
            return self.fly_to(pos, goal, V_NEAR)  # the safety filter slides along rock
        if obs.t >= self.next_plan_t:
            if stage == "explore":
                # explore towards the entrance: after metres of drift the old map and crumbs no
                # longer line up with the rock, but what we see now does
                self.path = self.plan(pos, goal, 3.0, frontier=True, window=PLAN_WINDOW)
                self.next_plan_t = obs.t + REPLAN_S
            else:
                self.path = self.plan(pos, goal, 2.0, frontier=False) if stage == "map" else []
                if not self.path:                 # the shortest way back along where we flew
                    self.path = self.crumb_path(pos, goal)
                self.next_plan_t = obs.t + RETURN_REPLAN_S
        c = self.carrot(pos)
        if c is None:
            return np.zeros(3)
        return self.fly_to(pos, c, self.vmax_ret)

    def crumb_path(self, pos, goal):
        """Shortest way to goal over the breadcrumbs: consecutive crumbs are linked (we flew
        that), and so are crumbs close together, which cuts out the side trips of exploring.
        Crumbs laid down at about the same time share the same odometry drift, so the way back
        stays clear of the double walls a drifted map grows."""
        C = np.asarray(self.crumbs)
        n = len(C)
        if n < 2:
            return [goal]
        i = np.arange(n - 1)
        pairs = cKDTree(C).query_pairs(CRUMB_LINK, output_type="ndarray")
        a = np.concatenate([i, pairs[:, 0]])
        b = np.concatenate([i + 1, pairs[:, 1]])
        w = np.linalg.norm(C[a] - C[b], axis=1) + 1e-3
        G = coo_matrix((w, (a, b)), shape=(n, n)).tocsr()
        s = int(np.argmin(np.linalg.norm(C - pos, axis=1)))
        g = int(np.argmin(np.linalg.norm(C - goal, axis=1)))
        _, pred = dijkstra(G, directed=False, indices=s, return_predecessors=True)
        path, c = [], g
        while c >= 0 and c != s:
            path.append(C[c])
            c = pred[c]
        path.append(C[s])
        path.reverse()
        return path + [goal]

    def in_staging(self, pos):
        if self.staging is None:
            return False
        lo, hi = self.staging
        return bool(np.all(pos >= lo) and np.all(pos <= hi))

    def do_home(self, obs, pos):
        off = self.gps_off if self.gps_off is not None else np.zeros(3)
        home = self.base - off                    # base in the (drifted) odom frame
        home[2] = self.base[2] - off[2]
        dxy = np.linalg.norm((home - pos)[:2])
        speed = np.linalg.norm(obs.vel[:2]) if obs.vel is not None else 0.0
        if self.touchdown_t is None and dxy < 0.8 and speed < 0.4:
            self.touchdown_t = obs.t
        if self.touchdown_t is not None:
            # come down ourselves, holding the spot: after the land command nothing holds it,
            # and the turbulence right above the ground had slid us 2.5 m, out of the 3 m circle
            # the rangefinder reads nothing (inf) below its minimum range: inf right after a
            # short reading means we are on the ground. Missing that, we had slid along it 1.5 s
            rd_ok = np.isfinite(obs.range_down)
            low = (rd_ok and obs.range_down < TOUCH_H) or (not rd_ok and self.last_rd < 0.5)
            if rd_ok:
                self.last_rd = obs.range_down
            if low or obs.t - self.touchdown_t > TOUCH_MAX_S:
                return np.zeros(3), True
            v = self.fly_to(pos, home, V_TOUCH_XY)
            # ease off near the ground: 0.8 m/s all the way had touched down as a 0.8 m/s hit
            rd = obs.range_down if np.isfinite(obs.range_down) else 1.0
            v[2] = -float(np.clip(1.2 * (rd - 0.1), V_TOUCH_LOW, V_TOUCH))
            return v, False
        # no fix yet: still under the rock at the mouth, and the odometry may be off by metres
        v = self.fly_to(pos, home, V_OUTSIDE if obs.gps is not None else V_MOUTH)
        if obs.gps is not None and dxy < PRE_DXY and np.isfinite(obs.range_down):
            # sink on the way in, by the rangefinder (GPS height is off by up to 2 m)
            v[2] = np.clip(1.2 * (PRE_H - obs.range_down), -V_TOUCH, V_TOUCH)
        return v, False

    def check_blocked(self, t, pos, v):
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

    def check_stuck(self, t, pos, v):
        t0, p0 = self.stuck_ref
        if t - self.progress_ref[0] > PROGRESS_S:     # bobbing about without getting anywhere
            moved = np.linalg.norm(pos - self.progress_ref[1])
            self.progress_ref = (t, pos.copy())
            if moved < PROGRESS_M and self.mode == "explore":
                t0 = -np.inf
        if self.mode == "return" and t - self.return_ref[0] > RETURN_PROGRESS_S:
            moved = np.linalg.norm(pos - self.return_ref[1])
            self.return_ref = (t, pos.copy())
            if moved < RETURN_PROGRESS_M:
                t0 = -np.inf
        if t0 > -np.inf and (np.linalg.norm(v) < 0.3 or np.linalg.norm(pos - p0) > 0.6):
            self.stuck_ref = (t, pos.copy())
            return
        if t - t0 > STUCK_S:
            if self.goal is not None and self.mode in ("explore", "search"):
                self.banned.append(self.goal.copy())
            if self.mode == "return":
                self.return_stage += 1            # next way home in RETURN_ORDER
            self.goal, self.path = None, []
            self.next_plan_t = t
            self.stuck_ref = (t, pos.copy())

    def debug(self):
        out = {"mode": self.mode + (f" ({self.plan_fail})" if self.plan_fail else "")}
        if self.path:
            out["path"] = [list(map(float, p)) for p in self.path[::3]]
        if self.goal is not None:
            out["goal"] = list(map(float, self.goal))
        return out


Agent = TeamAgent
