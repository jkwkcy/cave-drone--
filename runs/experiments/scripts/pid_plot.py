"""PID error plots (SVG, no matplotlib in the env) from pid_log csv files, for the report.
python pid_plot.py pid/pid_log_seed0.csv [pid/pid_log_seed0_Ponly.csv]"""
import sys, csv, numpy as np
C = ["#2a6fdb", "#e0782f", "#2f9e5b", "#888"]
def load(p):
    R = list(csv.DictReader(open(p)))
    t = np.array([float(r["t"]) for r in R]); wp = np.array([-1 if r["wp"] == "home" else int(r["wp"]) for r in R])
    e = np.array([[float(r[k]) for k in ("ex", "ey", "ez")] for r in R]); return t, wp, e
def svg(path, title, xl, yl, series, vlines=(), W=900, H=320):
    L, R_, T, B = 60, 20, 34, 44
    xs = np.concatenate([s[1] for s in series]); ys = np.concatenate([s[2] for s in series])
    x0, x1 = xs.min(), xs.max(); y0, y1 = min(0, ys.min()), ys.max() * 1.05 or 1
    X = lambda x: L + (x - x0) / (x1 - x0 or 1) * (W - L - R_); Y = lambda y: H - B - (y - y0) / (y1 - y0) * (H - T - B)
    o = [f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" font-family="sans-serif" font-size="12">',
         f'<rect width="{W}" height="{H}" fill="white"/><text x="{W/2}" y="20" text-anchor="middle" font-size="14">{title}</text>']
    for k in range(6):
        yv = y0 + (y1 - y0) * k / 5; o.append(f'<line x1="{L}" x2="{W-R_}" y1="{Y(yv):.1f}" y2="{Y(yv):.1f}" stroke="#eee"/>'
                                               f'<text x="{L-6}" y="{Y(yv)+4:.1f}" text-anchor="end">{yv:.1f}</text>')
        xv = x0 + (x1 - x0) * k / 5; o.append(f'<text x="{X(xv):.1f}" y="{H-B+16}" text-anchor="middle">{xv:.0f}</text>')
    for v in vlines: o.append(f'<line x1="{X(v):.1f}" x2="{X(v):.1f}" y1="{T}" y2="{H-B}" stroke="#bbb" stroke-dasharray="3,3"/>')
    for i, (lab, x, y) in enumerate(series):
        step = max(1, len(x) // 3000)
        pts = " ".join(f"{X(a):.1f},{Y(b):.1f}" for a, b in zip(x[::step], y[::step]))
        o.append(f'<polyline fill="none" stroke="{C[i]}" stroke-width="1.3" points="{pts}"/>')
        o.append(f'<rect x="{W-R_-190}" y="{T+6+i*16}" width="12" height="3" fill="{C[i]}"/><text x="{W-R_-172}" y="{T+11+i*16}">{lab}</text>')
    o.append(f'<text x="{(L+W-R_)/2}" y="{H-8}" text-anchor="middle">{xl}</text>'
             f'<text x="14" y="{(T+H-B)/2}" transform="rotate(-90 14 {(T+H-B)/2})" text-anchor="middle">{yl}</text></svg>')
    open(path, "w", encoding="utf-8").write("\n".join(o))
t, wp, e = load(sys.argv[1]); n = np.linalg.norm(e, axis=1); r = wp >= 0
svg("pid/pid_error_seed0_full.svg", "Seed 0, PID: distance to the current waypoint, whole flight", "t [s]", "|error| [m]", [("|error|", t, n)])
k = (t >= 60) & (t <= 75)
sw = t[k][1:][np.diff(wp[k]) != 0]
svg("pid/pid_error_seed0_zoom.svg", "Zoom 60-75 s: after each switch to the next waypoint (dashed) the error falls", "t [s]", "error [m]",
    [("ex", t[k], e[k, 0]), ("ey", t[k], e[k, 1]), ("ez", t[k], e[k, 2])], sw)
h = wp == -1
if h.any():
    svg("pid/pid_home_seed0.svg", "Final approach: PID on GPS to the base, then land", "t since leaving the route [s]", "m",
        [("horizontal |error| (GPS)", t[h] - t[h][0], np.linalg.norm(e[h, :2], axis=1)), ("height error (rangefinder)", t[h] - t[h][0], np.abs(e[h, 2]))])
starts = np.r_[0, np.flatnonzero(np.diff(wp) != 0) + 1]; dur = np.diff(np.r_[t[starts], t[-1]])
print(f"seed0 PID: waypoints {len(starts)}, mean |error| on route {n[r].mean():.2f} m, time per waypoint median {np.median(dur):.2f} s (max {dur.max():.1f} s), end {t[-1]:.1f} s")
if len(sys.argv) > 2:
    t2, wp2, e2 = load(sys.argv[2]); n2 = np.linalg.norm(e2, axis=1)
    def seg(tt, nn, ww):
        s = np.r_[0, np.flatnonzero(np.diff(ww) != 0) + 1]; i = s[tt[s] >= 60][0]; j = s[tt[s] >= 75][0]; return tt[i:j] - tt[i], nn[i:j]
    a, b = seg(t, n, wp), seg(t2, n2, wp2)
    svg("pid/pid_vs_p_seed0.svg", "Same waypoints from 60 s: PID vs P only", "t [s]", "|error| [m]",
        [("PID (1.0, 0.05, 0.3)", *a), ("P only (1.0, 0, 0)", *b)])
    s2 = np.r_[0, np.flatnonzero(np.diff(wp2) != 0) + 1]; d2 = np.diff(np.r_[t2[s2], t2[-1]])
    print(f"seed0 P only: mean |error| on route {n2[wp2>=0].mean():.2f} m, time per waypoint median {np.median(d2):.2f} s, end {t2[-1]:.1f} s")
