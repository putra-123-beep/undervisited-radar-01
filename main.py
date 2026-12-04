#!/usr/bin/env python3
"""Undervisited Radar: rank the Roblox games most likely to pass 100k visits in 30 days.

Reads one snapshot (/input/<id>.in) and writes {"ranked": [...]} to /output/<id>.out.
Model: logistic regression on 25 features (sustained-growth slopes, spike/jump
penalties, favorites share, session length, level vs the visits still needed),
fit on the kit's 12 public practice snapshots (LODO 11/12 pass at bar 0.4).
Week kind comes from the platform drift of established games (median last-7 /
first-7 daily visits): <0.90 -> a no-breakout week, answer empty; >=1.15 viral
(up to 10 picks), >=0.95 normal (up to 4), else quiet (up to 2). Deterministic:
ties break by game id. Standard library only.
"""
import json
import math
import os
import sys

# Logistic weights fitted on the 12 public practice snapshots (l2=3).
W = [0.520452, 0.554518, 0.758277, -0.195116, 0.045358, -0.132288, -0.425449,
     0.374261, 0.339096, -0.091879, 0.480038, 0.201114, 0.116641, 0.106051,
     0.529504, 0.173856, 0.026984, 0.650423, -0.421002, -0.290588, -0.082211,
     0.11345, 0.348675, 0.029881, 0.292024]
B = -5.183654
MU = [4.624823, 4.712229, 0.015532, 0.017356, 0.060508, 1.082297, 0.629082,
      0.051764, 13.718151, 3.572775, -3.452491, 0.852258, 0.384775, 0.360331,
      0.103397, 0.088478, 0.52129, 1.005453, 0.357932, 0.451309, 0.741954,
      0.833856, 0.354249, 0.127312, 0.126942]
SD = [1.50224, 1.546112, 0.085955, 0.119751, 0.125645, 1.930075, 0.439543,
      0.027738, 7.252476, 1.581743, 1.584297, 0.287697, 0.335252, 0.31738,
      0.602565, 0.403347, 0.355916, 0.138133, 0.717826, 0.791656, 1.868189,
      0.315571, 0.91348, 0.333322, 0.33566]
THRESH = 0.1


def median(xs):
    s = sorted(xs)
    n = len(s)
    if n == 0:
        return 0.0
    return s[n // 2] if n % 2 else (s[n // 2 - 1] + s[n // 2]) / 2.0


def logslope(d, xs):
    """Slope and R^2 of log(d) on x over the days with d > 0."""
    pts = [(x, math.log(v)) for x, v in zip(xs, d) if v > 0]
    if len(pts) < 3:
        return 0.0, 0.0
    n = len(pts)
    sx = sum(p[0] for p in pts)
    sy = sum(p[1] for p in pts)
    sxx = sum(p[0] * p[0] for p in pts)
    sxy = sum(p[0] * p[1] for p in pts)
    den = n * sxx - sx * sx
    slope = (n * sxy - sx * sy) / den if den else 0.0
    inter = (sy - slope * sx) / n
    my = sy / n
    ss_res = sum((y - (slope * x + inter)) ** 2 for x, y in pts)
    ss_tot = sum((y - my) ** 2 for _, y in pts)
    return slope, (1.0 - ss_res / ss_tot) if ss_tot > 1e-9 else 0.0


def clip(x, lo, hi):
    return lo if x < lo else hi if x > hi else x


def features(g, pm):
    d = [float(v) for v in g["daily_visits"]]
    n = len(d)
    v = float(g["visits"])
    l3 = sum(d[-3:]) / 3.0
    l7 = sum(d[-7:]) / 7.0
    f7 = sum(d[:7]) / 7.0
    s14, r14 = logslope(d, list(range(n)))
    s7, r7 = logslope(d[-7:], list(range(7)))
    ma = [(d[i] + d[i + 1] + d[i + 2]) / 3.0 for i in range(n - 2)] if n >= 3 else d[:]
    sma, _ = logslope(ma, list(range(len(ma))))
    need = (100000.0 - v) / 30.0
    above = sum(1 for x in d[-7:] if x > max(f7, 1.0)) / 7.0
    jump = 1.0
    for t in range(max(1, n - 6), n):
        if d[t - 1] >= 50 and d[t] > 0:
            jump = max(jump, d[t] / d[t - 1])
    jump14 = 1.0
    for t in range(1, n):
        if d[t - 1] >= 50 and d[t] > 0:
            jump14 = max(jump14, d[t] / d[t - 1])
    med7 = median(d[-7:])
    medf = median(d[:7])
    cons = sum(1 for x in d[-7:] if 0.5 * max(med7, 1.0) <= x <= 2.0 * max(med7, 1.0)) / 7.0
    srt = sorted(d[-7:])
    iso = srt[-1] / max(srt[-2], 1.0) if len(srt) > 1 else 1.0
    nzb = sum(1 for x in d if x > 0)
    is_new = 1.0 if nzb <= 4 else 0.0
    fav = min(float(g["favorites"]) / max(v, 1.0), 0.12)
    sess = min(float(g["avg_session_min"]), 30.0)
    return [
        math.log1p(l7),
        math.log1p(l3),
        clip(s14, -0.2, 0.4),
        clip(s7, -0.2, 0.4),
        clip(sma, -0.2, 0.4),
        math.log(max(l7, 1.0) / max(f7, 1.0)),
        math.log(max(d) / max(l7, 1.0)),
        fav,
        sess,
        math.log(max(float(g["days_since_release"]), 1.0)),
        math.log(max(l7, 1.0) / need),
        nzb / n,
        r14,
        r7,
        math.log(max(d[-1], 1.0) / max(l7, 1.0)),
        math.log(max(l3, 1.0) / max(l7, 1.0)),
        above,
        pm,
        math.log(jump),
        math.log(jump14),
        math.log(max(med7, 1.0) / max(medf, 1.0)),
        cons,
        math.log(iso),
        is_new,
        is_new * pm,
    ]


def platform_median(games):
    ratios = []
    for g in games:
        if g["visits"] >= 25000:
            d = g["daily_visits"]
            a = sum(d[:7]) / 7.0
            if a > 0:
                ratios.append((sum(d[-7:]) / 7.0) / a)
    return median(ratios) if ratios else 1.0


def rank_snapshot(snap):
    games = snap["games"]
    pm = platform_median(games)
    if pm < 0.90:
        return []
    maxpicks = 10 if pm >= 1.15 else 4 if pm >= 0.95 else 2
    scored = []
    for g in games:
        if g["visits"] >= 25000:
            continue
        f = features(g, pm)
        z = B + sum(w * (x - m) / s for w, x, m, s in zip(W, f, MU, SD))
        p = 1.0 / (1.0 + math.exp(-max(-30.0, min(30.0, z))))
        scored.append((p, g["id"]))
    scored.sort(key=lambda t: (-t[0], t[1]))
    return [gid for p, gid in scored if p >= THRESH][:maxpicks]


def main():
    in_dir = os.environ.get("MAKEFUN_INPUT_DIR", "/input")
    out_dir = os.environ.get("MAKEFUN_OUTPUT_DIR", "/output")
    args = sys.argv[1:]
    for i, a in enumerate(args):
        if a == "--input" and i + 1 < len(args):
            in_dir = args[i + 1]
        elif a == "--output" and i + 1 < len(args):
            out_dir = args[i + 1]
    names = sorted(f for f in os.listdir(in_dir) if f.endswith(".in")) if os.path.isdir(in_dir) else []
    if not names and len(args) == 1 and args[0].endswith(".in"):
        names = [os.path.basename(args[0])]
        in_dir = os.path.dirname(args[0]) or "."
    os.makedirs(out_dir, exist_ok=True)
    for name in names:
        cid = name[:-3]
        with open(os.path.join(in_dir, name), "r", encoding="utf-8-sig") as fh:
            snap = json.load(fh)
        ranked = rank_snapshot(snap)
        with open(os.path.join(out_dir, cid + ".out"), "w", encoding="utf-8") as fh:
            fh.write(json.dumps({"ranked": ranked}, separators=(",", ":")) + "\n")


if __name__ == "__main__":
    main()
