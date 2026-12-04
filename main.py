#!/usr/bin/env python3
"""Undervisited Radar: rank the next Roblox breakout.

Reads one snapshot JSON (games with 14 daily visit counts), projects each
eligible game (<25k visits) 30 days ahead with a despiked log-linear growth
model gated by a logistic breakout probability, and writes the top picks.
Stdlib only, no network, fully deterministic.

Model (calibrated on the 12 public practice snapshots):
- Despike: a day-over-day jump >3x is clipped to the previous day's level.
- Growth: log-linear slope fitted on nonzero days only, 14-day window and
  last-7-day window blended 50/50, capped at 0.20/day. Games with fewer
  than 5 nonzero days are capped at 0.05 (0.20 in a viral week).
- Level: recency-weighted mean of the last 3 despiked days, weights 2/5/5.
- 30-day projection: level * sum(((1+g)*0.96)^t, t=1..30) * staying power,
  staying = clip(0.6 + 2.5*fav_share + 0.016*session_min, 0.6, 1.5).
- Gate: p = sigmoid(5*ln((visits+proj)/100k) + 0.5*(nonzero_days/14)) > 0.50.
  Ranked by p*(1+2*g), at most 10, ties broken by game id.
- Week kind from the data: mean log-slope of established (>=25k) games
  ("drift") below -0.008 means a week where nothing broke out -> empty
  list. The same drift sets the list cap (10/7/5/4); a viral week is
  flagged by the median nonzero-day slope of eligible games (>= 0.015).
"""
import json
import math
import os
import sys

CAP = 25000            # eligibility ceiling
GOAL = 100000          # breakout threshold
DECAY = 0.96           # daily growth decay in the 30-day projection
G_CAP = 0.20           # cap on fitted daily growth
P_MIN = 0.50           # logistic gate: only p > P_MIN is listed
DRIFT_EMPTY = -0.008   # established-game drift below this -> empty list
VIRAL_MED = 0.015      # median-slope marker for a viral week
YOUNG_CAP = 0.05       # growth cap for games with <5 nonzero days
YOUNG_CAP_VIRAL = 0.20


def despike(xs):
    """Clip a day-over-day jump >3x back to the previous day's level."""
    out = []
    for x in xs:
        if out and out[-1] > 0 and x > 3 * out[-1]:
            out.append(out[-1])
        else:
            out.append(x)
    return out


def slope_log1p(xs):
    """Least-squares slope of log1p(daily) over the whole window."""
    n = len(xs)
    if n < 2:
        return 0.0
    ys = [math.log1p(x) for x in xs]
    mx = (n - 1) / 2.0
    my = sum(ys) / n
    den = sum((i - mx) ** 2 for i in range(n))
    if den == 0:
        return 0.0
    return sum((i - mx) * (y - my) for i, y in enumerate(ys)) / den


def slope_nonzero(xs):
    """Least-squares slope of log(daily) fitted on nonzero days only."""
    pts = [(i, math.log(x)) for i, x in enumerate(xs) if x > 0]
    if len(pts) < 2:
        return 0.0
    n = len(pts)
    mx = sum(p[0] for p in pts) / n
    my = sum(p[1] for p in pts) / n
    den = sum((p[0] - mx) ** 2 for p in pts)
    if den == 0:
        return 0.0
    return sum((p[0] - mx) * (p[1] - my) for p in pts) / den


def median(vals):
    vals = sorted(vals)
    n = len(vals)
    if n == 0:
        return 0.0
    if n % 2:
        return vals[n // 2]
    return 0.5 * (vals[n // 2 - 1] + vals[n // 2])


def clip(v, lo, hi):
    return lo if v < lo else hi if v > hi else v


def growth_sum(base, days=30):
    """Sum of base^t for t = 1..days (geometric series, no closed form)."""
    total, term = 0.0, base
    for _ in range(days):
        total += term
        term *= base
    return total


def score_game(g, visits, daily, viral):
    """Logistic breakout probability p and ranking score, or None."""
    ds = despike(daily)
    nz = sum(1 for x in ds if x > 0)
    growth = 0.5 * slope_nonzero(ds)
    growth += 0.5 * (slope_nonzero(ds[-7:]) if len(ds) >= 7
                     else slope_nonzero(ds))
    if nz < 5:
        growth = min(growth, YOUNG_CAP_VIRAL if viral else YOUNG_CAP)
    growth = min(growth, G_CAP)
    if len(ds) >= 3:
        level = (2 * ds[-3] + 5 * ds[-2] + 5 * ds[-1]) / 12.0
    elif ds:
        level = sum(ds) / len(ds)
    else:
        level = 0.0
    try:
        fav_share = float(g.get("favorites", 0) or 0) / visits if visits else 0.0
    except (TypeError, ValueError):
        fav_share = 0.0
    try:
        sess = float(g.get("avg_session_min", 0) or 0)
    except (TypeError, ValueError):
        sess = 0.0
    stay = clip(0.6 + 2.5 * fav_share + 0.016 * sess, 0.6, 1.5)
    total = visits + level * growth_sum((1.0 + growth) * DECAY) * stay
    z = 5.0 * math.log(total / GOAL) + 0.5 * (nz / 14.0) if total > 0 else -99.0
    p = 1.0 / (1.0 + math.exp(-z)) if z > -30 else 0.0
    if p > P_MIN:
        return p * (1.0 + 2.0 * growth)
    return None


def clean(games):
    """Split snapshot games into (eligible, established) daily series."""
    elig, est = [], []
    for g in games:
        if not isinstance(g, dict):
            continue
        try:
            visits = int(g.get("visits", 0))
        except (TypeError, ValueError):
            continue
        daily = g.get("daily_visits") or []
        if not isinstance(daily, list):
            daily = []
        daily = [int(x) if isinstance(x, (int, float)) else 0 for x in daily]
        (elig if visits < CAP else est).append((g, visits, daily))
    return elig, est


def rank(games):
    elig, est = clean(games)
    if not elig:
        return []

    # Week kind 1: platform drift from established games. A week where
    # nothing broke out drifts down hard; answer with an empty list.
    drift = (sum(slope_log1p(d) for _, _, d in est) / len(est)) if est else 0.0
    if drift < DRIFT_EMPTY:
        return []

    # Week kind 2: viral marker = median nonzero-day slope (despiked) over
    # eligible games with at least 5 nonzero days. Viral weeks sit >=0.024,
    # everything else <=0.006, so 0.015 splits them with a wide margin.
    med = median([slope_nonzero(despike(d))
                  for _, _, d in elig
                  if sum(1 for x in d if x > 0) >= 5])
    viral = med >= VIRAL_MED

    # List length follows the week kind (via drift): viral 10, strong 7,
    # middling 5, weak 4. The p-gate below already shortens quiet weeks.
    max_n = 10 if drift >= 0.03 else 7 if drift >= 0.015 else 5 if drift >= 0 else 4

    scored = []
    for g, visits, daily in elig:
        s = score_game(g, visits, daily, viral)
        if s is not None:
            scored.append((s, str(g.get("id"))))
    scored.sort(key=lambda t: (-t[0], t[1]))
    return [gid for _, gid in scored[:max_n]]


def load_games(path):
    try:
        with open(path, encoding="utf-8") as f:
            data = json.load(f)
    except (OSError, ValueError):
        return []
    if not isinstance(data, dict):
        return []
    games = data.get("games")
    return games if isinstance(games, list) else []


def main(argv):
    if len(argv) >= 3:
        in_path, out_path = argv[1], argv[2]
    elif len(argv) == 2:
        in_path = argv[1]
        out_path = os.path.join("/output", os.path.basename(in_path)[:-3] + ".out")
    else:
        try:
            names = sorted(n for n in os.listdir("/input") if n.endswith(".in"))
        except OSError:
            names = []
        if not names:
            return 0
        in_path = os.path.join("/input", names[0])
        out_path = os.path.join("/output", names[0][:-3] + ".out")
    try:
        os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)
    except OSError:
        pass
    try:
        with open(out_path, "w", encoding="utf-8") as f:
            f.write(json.dumps({"ranked": rank(load_games(in_path))},
                               separators=(",", ":")))
    except OSError:
        pass
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
