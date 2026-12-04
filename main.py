#!/usr/bin/env python3
# undervisited-radar: which under-25k-visit Roblox games are about to break out?
#
# For every snapshot in the input directory we rank the games most likely to
# cross 100k visits within 30 days, and write {"ranked": [...]} per snapshot.
#
# How it works, in brief:
#   * A "platform drift" number is taken from the established games
#     (visits >= 25000): the median of (mean of the last 7 daily visits) /
#     (mean of the first 7 daily visits). A week where that median is under
#     0.90 is a dead week -- nobody is breaking out, so we answer with an
#     empty list. Otherwise the drift also caps how many picks we may make:
#     10 when it is >= 1.15 (viral week), 4 when >= 0.95 (normal week),
#     2 below that (quiet week).
#   * Each eligible game (visits < 25000) gets 25 features describing its
#     growth shape -- log-linear slopes over the whole history, the last
#     week, and a 3-day moving average; how the last week compares with the
#     first week; jump/spike behaviour; favorites share; session length;
#     how much runway is left before 100k; and a couple of newness flags.
#   * A logistic regression (fitted on the 12 public practice snapshots,
#     leave-one-out 11/12 above the 0.4 bar) turns the features into a
#     probability. Games are ordered by probability, ties by game id so the
#     output is fully deterministic, and only p >= 0.1 makes the cut.
#
# Python 3.13 standard library only; no third-party packages.

import json
import math
import os
import sys

# --- fitted model -----------------------------------------------------------
# One weight, mean and standard deviation per feature, in feature order.
WEIGHTS = [
    0.520452,
    0.554518,
    0.758277,
    -0.195116,
    0.045358,
    -0.132288,
    -0.425449,
    0.374261,
    0.339096,
    -0.091879,
    0.480038,
    0.201114,
    0.116641,
    0.106051,
    0.529504,
    0.173856,
    0.026984,
    0.650423,
    -0.421002,
    -0.290588,
    -0.082211,
    0.11345,
    0.348675,
    0.029881,
    0.292024,
]
INTERCEPT = -5.183654
FEATURE_MEANS = [
    4.624823,
    4.712229,
    0.015532,
    0.017356,
    0.060508,
    1.082297,
    0.629082,
    0.051764,
    13.718151,
    3.572775,
    -3.452491,
    0.852258,
    0.384775,
    0.360331,
    0.103397,
    0.088478,
    0.52129,
    1.005453,
    0.357932,
    0.451309,
    0.741954,
    0.833856,
    0.354249,
    0.127312,
    0.126942,
]
FEATURE_SDS = [
    1.50224,
    1.546112,
    0.085955,
    0.119751,
    0.125645,
    1.930075,
    0.439543,
    0.027738,
    7.252476,
    1.581743,
    1.584297,
    0.287697,
    0.335252,
    0.31738,
    0.602565,
    0.403347,
    0.355916,
    0.138133,
    0.717826,
    0.791656,
    1.868189,
    0.315571,
    0.91348,
    0.333322,
    0.33566,
]

P_CUTOFF = 0.1          # minimum probability to be ranked at all
DEAD_WEEK = 0.90        # platform drift below this -> empty answer
VIRAL_WEEK = 1.15       # drift at/above this -> up to 10 picks
NORMAL_WEEK = 0.95      # drift at/above this -> up to 4 picks (else 2)
VISITS_CAP = 25000      # only games below this are eligible
TARGET_VISITS = 100000  # breakout target, 30 days out


def clamp(value, low, high):
    if value < low:
        return low
    if value > high:
        return high
    return value


def middle(values):
    """Median of a list of numbers (0.0 for an empty list)."""
    ordered = sorted(values)
    count = len(ordered)
    if count == 0:
        return 0.0
    half = count // 2
    if count % 2:
        return float(ordered[half])
    return (ordered[half - 1] + ordered[half]) / 2.0


def log_fit(series):
    """Slope and R^2 of log(daily) regressed on day index.

    Only days with a positive count are used. Fewer than three usable days
    means no fit: slope 0 and R^2 0.
    """
    points = [(idx, math.log(val)) for idx, val in enumerate(series) if val > 0]
    if len(points) < 3:
        return 0.0, 0.0
    n = float(len(points))
    sx = sum(x for x, _ in points)
    sy = sum(y for _, y in points)
    sxx = sum(x * x for x, _ in points)
    sxy = sum(x * y for x, y in points)
    denom = n * sxx - sx * sx
    slope = (n * sxy - sx * sy) / denom if denom else 0.0
    intercept = (sy - slope * sx) / n
    mean_y = sy / n
    resid = sum((y - (slope * x + intercept)) ** 2 for x, y in points)
    total = sum((y - mean_y) ** 2 for _, y in points)
    r2 = (1.0 - resid / total) if total > 1e-9 else 0.0
    return slope, r2


def biggest_jump(daily, start):
    """Largest day-over-day ratio from index `start` onward.

    A jump only counts when the previous day had at least 50 visits, so
    tiny denominators cannot fake a breakout. No qualifying jump -> 1.0.
    """
    best = 1.0
    for t in range(max(1, start), len(daily)):
        prev = daily[t - 1]
        if prev >= 50 and daily[t] > 0:
            best = max(best, daily[t] / prev)
    return best


def game_features(game, drift):
    """The 25 model features for one game, in the order the weights expect."""
    daily = [float(v) for v in game["daily_visits"]]
    n = len(daily)
    visits = float(game["visits"])

    last7 = daily[-7:]
    first7 = daily[:7]
    mean_last7 = sum(last7) / 7.0
    mean_first7 = sum(first7) / 7.0
    mean_last3 = sum(daily[-3:]) / 3.0

    slope_all, r2_all = log_fit(daily)
    slope_week, r2_week = log_fit(last7)

    # 3-day moving average, then the same log-linear slope over it.
    if n >= 3:
        smoothed = [
            (daily[i] + daily[i + 1] + daily[i + 2]) / 3.0 for i in range(n - 2)
        ]
    else:
        smoothed = list(daily)
    slope_smooth, _ = log_fit(smoothed)

    # How much headroom is left: visits still needed, spread over 30 days.
    needed_per_day = (TARGET_VISITS - visits) / 30.0

    med_last7 = middle(last7)
    med_first7 = middle(first7)
    med_floor = max(med_last7, 1.0)

    # Share of the last week sitting near the week's own median -- a
    # sustained plateau rather than one lucky day.
    steady = sum(
        1 for x in last7 if 0.5 * med_floor <= x <= 2.0 * med_floor
    ) / 7.0

    # How isolated is the week's biggest day from the second biggest?
    week_sorted = sorted(last7)
    isolation = (
        week_sorted[-1] / max(week_sorted[-2], 1.0)
        if len(week_sorted) > 1
        else 1.0
    )

    active_days = sum(1 for x in daily if x > 0)
    is_new = 1.0 if active_days <= 4 else 0.0

    return [
        math.log1p(mean_last7),
        math.log1p(mean_last3),
        clamp(slope_all, -0.2, 0.4),
        clamp(slope_week, -0.2, 0.4),
        clamp(slope_smooth, -0.2, 0.4),
        math.log(max(mean_last7, 1.0) / max(mean_first7, 1.0)),
        math.log(max(daily) / max(mean_last7, 1.0)),
        min(float(game["favorites"]) / max(visits, 1.0), 0.12),
        min(float(game["avg_session_min"]), 30.0),
        math.log(max(float(game["days_since_release"]), 1.0)),
        math.log(max(mean_last7, 1.0) / needed_per_day),
        active_days / n,
        r2_all,
        r2_week,
        math.log(max(daily[-1], 1.0) / max(mean_last7, 1.0)),
        math.log(max(mean_last3, 1.0) / max(mean_last7, 1.0)),
        sum(1 for x in last7 if x > max(mean_first7, 1.0)) / 7.0,
        drift,
        math.log(biggest_jump(daily, n - 6)),
        math.log(biggest_jump(daily, 1)),
        math.log(max(med_last7, 1.0) / max(med_first7, 1.0)),
        steady,
        math.log(isolation),
        is_new,
        is_new * drift,
    ]


def breakout_probability(game, drift):
    feats = game_features(game, drift)
    z = INTERCEPT
    for w, x, mu, sd in zip(WEIGHTS, feats, FEATURE_MEANS, FEATURE_SDS):
        z += w * (x - mu) / sd
    z = clamp(z, -30.0, 30.0)
    return 1.0 / (1.0 + math.exp(-z))


def platform_drift(games):
    """Median last-7/first-7 ratio across the established games.

    Games whose first week averages zero visits carry no signal and are
    skipped. With no established games at all, assume a neutral week (1.0).
    """
    ratios = []
    for game in games:
        if game["visits"] >= VISITS_CAP:
            daily = game["daily_visits"]
            first_mean = sum(daily[:7]) / 7.0
            if first_mean > 0:
                ratios.append((sum(daily[-7:]) / 7.0) / first_mean)
    return middle(ratios) if ratios else 1.0


def rank_snapshot(snapshot):
    games = snapshot["games"]
    drift = platform_drift(games)
    if drift < DEAD_WEEK:
        return []
    if drift >= VIRAL_WEEK:
        max_picks = 10
    elif drift >= NORMAL_WEEK:
        max_picks = 4
    else:
        max_picks = 2

    scored = []
    for game in games:
        if game["visits"] >= VISITS_CAP:
            continue
        scored.append((breakout_probability(game, drift), game["id"]))
    # Highest probability first; game id breaks ties deterministically.
    scored.sort(key=lambda item: (-item[0], item[1]))
    return [gid for prob, gid in scored if prob >= P_CUTOFF][:max_picks]


def parse_dirs(argv):
    """Input/output dirs: --input/--output flags win, then env, then defaults."""
    in_dir = os.environ.get("MAKEFUN_INPUT_DIR", "/input")
    out_dir = os.environ.get("MAKEFUN_OUTPUT_DIR", "/output")
    i = 0
    while i < len(argv):
        if argv[i] == "--input" and i + 1 < len(argv):
            in_dir = argv[i + 1]
            i += 2
        elif argv[i] == "--output" and i + 1 < len(argv):
            out_dir = argv[i + 1]
            i += 2
        else:
            i += 1
    return in_dir, out_dir


def main():
    in_dir, out_dir = parse_dirs(sys.argv[1:])
    if os.path.isdir(in_dir):
        names = sorted(f for f in os.listdir(in_dir) if f.endswith(".in"))
    elif len(sys.argv) == 2 and sys.argv[1].endswith(".in"):
        # Convenience: `main.py path/to/case.in` processes that one file.
        in_dir = os.path.dirname(sys.argv[1]) or "."
        names = [os.path.basename(sys.argv[1])]
    else:
        names = []
    os.makedirs(out_dir, exist_ok=True)
    for name in names:
        case_id = name[:-3]
        with open(os.path.join(in_dir, name), encoding="utf-8-sig") as fh:
            snapshot = json.load(fh)
        ranked = rank_snapshot(snapshot)
        with open(os.path.join(out_dir, case_id + ".out"), "w", encoding="utf-8") as fh:
            fh.write(json.dumps({"ranked": ranked}, separators=(",", ":")) + "\n")


if __name__ == "__main__":
    main()
