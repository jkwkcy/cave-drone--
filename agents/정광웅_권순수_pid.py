"""정광웅, 권순수 조, step 1: fly a recorded keyboard route with a PID position loop.

    python -m agents.waypoints runs/manual_20261204_082213.jsonl     # -> runs/route.json (380 waypoints)
    python -m cavesim.run --agent agents.정광웅_권순수_pid --map rescue_easy --drones 1 --lidar lite

Started from agents/pid_follower.py. The route is a list of positions in the odometry frame
(agents.waypoints, one every 2 m of the keyboard flight). The drone aims at one waypoint at a
time and moves on once within ACCEPT_R (2 m, the waypoint spacing) of it, so it does not
brake at every waypoint.

* PID.update(): P on the position error, I on its integral (clipped to +-i_limit so it cannot
  wind up while rock holds us), D on the change of the error. Gains KP, KI, KD tuned on seed 0;
  with P alone the drone overshot the turns and crashed into a wall at 164 s.
* Speed: at most V_MAX_XY horizontally (the recorded route runs close to the walls), 1.5 m/s
  vertically.
* Last leg: the keyboard flight landed 3.7 m from the base, outside the 3 m circle. So once past
  the survivor and back under open sky within HOME_R of the base, the drone leaves the route and
  flies to the base by GPS (height by the rangefinder: GPS height is off by up to 2 m), then lands.

Every tick goes to runs/pid_log.csv (time, waypoint, error, command).
Results (runs/experiments/README.md, sec. 52-53): seed 0 (the recorded one) success, 380.7 s;
seeds 0-9: 4/10 within 500 s (seed 7 made it in 537 s).
The failures come from odometry drift: on another seed the recorded positions are metres off
the real cave (a waypoint inside rock, a route passing the survivor too far off, a wall hit).
With ACCEPT_R 1 m it flew slower (570 s on seed 0, 6/10 within 1200 s) and hit the walls less.
"""
import csv
import json
from pathlib import Path

import numpy as np

from cavesim.api import Agent, Command

ROUTE = Path("runs/route.json")
LOG = Path("runs/pid_log.csv")
ACCEPT_R = 2.0        # m: this close to a waypoint, go on to the next. As far as the waypoints are apart (2 m),
                      # so we aim at the next one before braking for this one: 1.0 m took 570 s, 2.0 m 381 s (seed 0)
YAW_RATE_MAX = 0.8    # rad/s
KP, KI, KD = 1.0, 0.05, 0.3  # tuned on seed 0 (see runs/experiments/README.md, PID section)
V_MAX_XY = 2.0        # m/s: below the 3 m/s limit, the recorded route runs close to the walls
HOME_R = 10.0         # m (GPS, horizontal) from the base on the way back: leave the route, fly to the base
HOME_H = 1.0          # m above the ground (rangefinder) to come in at
LAND_R = 0.5          # m (horizontal) over the base, and moving under 0.3 m/s: give the land command


class PID:
    """Three-axis PID on the position error; returns a velocity command, m/s."""

    def __init__(self, kp, ki, kd, i_limit=2.0):
        self.kp, self.ki, self.kd = kp, ki, kd
        self.i_limit = i_limit          # m*s: cap on the integral, so it cannot wind up while blocked
        self.reset()

    def reset(self):
        self.integral = np.zeros(3)
        self.prev_error = None

    def update(self, error, dt):
        """error: waypoint - position (3,), odom frame. dt: s since the last call."""
        p = self.kp * error
        self.integral = np.clip(self.integral + error * dt, -self.i_limit, self.i_limit)
        i = self.ki * self.integral
        d = np.zeros(3) if self.prev_error is None or dt <= 0 else self.kd * (error - self.prev_error) / dt
        self.prev_error = error
        return p + i + d


class PIDFollower(Agent):
    def __init__(self, drone_id, n_drones, info):
        super().__init__(drone_id, n_drones, info)
        route = json.loads(ROUTE.read_text())
        self.wps = np.array(route["waypoints"], dtype=float)
        self.i = 0
        self.pid = PID(KP, KI, KD)
        self.vmax_xy = min(V_MAX_XY, info["max_speed_xy"])
        self.vmax_z = info["max_speed_z"]
        self.base = np.array(info["base"], float)
        self.survivor_wp = route.get("survivor_waypoint") or len(self.wps) // 2
        self.home = False             # on the last leg: flying to the base by GPS
        self.last_t = None
        LOG.parent.mkdir(parents=True, exist_ok=True)
        self.log = csv.writer(LOG.open("w", newline=""))
        self.log.writerow(["t", "wp", "ex", "ey", "ez", "vx", "vy", "vz"])

    def step(self, obs):
        if obs.landed:
            return Command()
        dt = 0.1 if self.last_t is None else obs.t - self.last_t
        self.last_t = obs.t

        # the keyboard flight landed 3.7 m from the base (outside the 3 m circle): once back out of
        # the cave, leave the route and fly to the base itself by GPS
        if not self.home and obs.gps is not None and self.i > self.survivor_wp \
                and np.linalg.norm((self.base - np.asarray(obs.gps))[:2]) < HOME_R:
            self.home = True
            self.pid.reset()
        if self.home:
            error = self.base - np.asarray(obs.gps)
            # height by the rangefinder: GPS height is off by up to 2 m, enough to fly into the ground
            rd = obs.range_down if np.isfinite(obs.range_down) else HOME_H
            error[2] = HOME_H - rd
            if np.linalg.norm(error[:2]) < LAND_R and np.linalg.norm(obs.vel[:2]) < 0.3:
                return Command(land=True)
            v = self.limit(self.pid.update(error, dt))
            self.log.writerow([round(obs.t, 1), "home", *np.round(error, 3), *np.round(v, 3)])
            return Command(vel=v)

        error = self.wps[self.i] - obs.pos
        if np.linalg.norm(error) < ACCEPT_R:
            if self.i == len(self.wps) - 1:
                return Command(land=True)
            self.i += 1
            self.pid.reset()
            error = self.wps[self.i] - obs.pos

        v = self.limit(self.pid.update(error, dt))
        self.log.writerow([round(obs.t, 1), self.i, *np.round(error, 3), *np.round(v, 3)])

        # Nose toward the waypoint, so the LiDAR and the viewer's FPV camera look where we go.
        want = np.arctan2(error[1], error[0])
        turn = (want - obs.yaw + np.pi) % (2 * np.pi) - np.pi
        yaw_rate = np.clip(1.5 * turn, -YAW_RATE_MAX, YAW_RATE_MAX) if np.hypot(error[0], error[1]) > 0.5 else 0.0
        return Command(vel=v, yaw_rate=yaw_rate)

    def limit(self, v):
        """Horizontal and vertical speed limits (3 and 1.5 m/s in the sim, V_MAX_XY here)."""
        v = v.copy()
        n = np.linalg.norm(v[:2])
        if n > self.vmax_xy:
            v[:2] *= self.vmax_xy / n
        v[2] = np.clip(v[2], -self.vmax_z, self.vmax_z)
        return v

    def debug(self):
        return {"path": self.wps[self.i:].tolist(), "goal": self.wps[self.i].tolist(), "mode": f"wp {self.i}/{len(self.wps)}"}


Agent = PIDFollower
