from functools import lru_cache
from itertools import combinations

import numpy as np
import pulp

RANGE_STEP = 10
RANGE_SPAN = 300


def _solve(rows, budget, max_games, relax):
    prob = pulp.LpProblem("season", pulp.LpMaximize)
    cat = "Continuous" if relax else "Binary"
    x = {r[0]: prob.add_variable(f"x_{r[0]}", 0, 1, cat=cat) for r in rows}
    prob += pulp.lpSum(es * x[g] for g, es, ep, skip in rows)
    prob += pulp.lpSum(ep * x[g] for g, es, ep, skip in rows) <= budget, "budget"
    prob += pulp.lpSum(x.values()) <= max_games, "games"
    for g, es, ep, skip in rows:
        if skip:
            prob += x[g] == 0, f"skip_{g}"
    prob.solve(pulp.HiGHS(msg=False))
    if pulp.LpStatus[prob.status] != "Optimal":
        raise RuntimeError(f"solver status {pulp.LpStatus[prob.status]}")
    return prob, x


def plan_season(rows, budget, max_games):
    rows = [tuple(r) for r in rows]
    prob, x = _solve(rows, budget, max_games, relax=False)
    picks = [g for g, *_ in rows if (x[g].value() or 0) > 0.5]
    chosen = [r for r in rows if r[0] in picks]
    return {
        "picks": picks,
        "objective": round(sum(r[1] for r in chosen), 2),
        "spend": round(sum(r[2] for r in chosen), 2),
        "x": {g: float(x[g].value() or 0.0) for g, *_ in rows},
    }


def check_constraints(rows, season, budget, max_games, tol=1e-6):
    skip = {r[0] for r in rows if r[3]}
    xs = season["x"].values()
    tests = {
        "spend within budget": season["spend"] <= budget + 0.005,
        "games within the limit": len(season["picks"]) <= max_games,
        "no skip game picked": not skip & set(season["picks"]),
        "every x is 0 or 1": all(min(abs(v), abs(v - 1)) <= tol for v in xs),
    }
    return {"passed": all(tests.values()), "tests": tests}


def budget_dual(rows, budget, max_games):
    prob, _ = _solve([tuple(r) for r in rows], budget, max_games, relax=True)
    return abs(float(prob.get_constraint_by_name("budget").pi or 0.0))


@lru_cache(maxsize=64)
def _range_cached(rows, budget, max_games):
    base = round(budget_dual(rows, budget, max_games), 6)
    deltas = [d for d in range(-RANGE_SPAN, RANGE_SPAN + 1, RANGE_STEP) if budget + d >= 0]
    duals = {d: round(budget_dual(rows, budget + d, max_games), 6) for d in deltas}
    lo = hi = 0
    while lo - RANGE_STEP in duals and duals[lo - RANGE_STEP] == base:
        lo -= RANGE_STEP
    while hi + RANGE_STEP in duals and duals[hi + RANGE_STEP] == base:
        hi += RANGE_STEP
    return {
        "dual": base,
        "low": budget + lo,
        "high": budget + hi,
        "low_open": lo == -RANGE_SPAN,
        "high_open": hi == RANGE_SPAN,
        "sweep": tuple((budget + d, duals[d]) for d in deltas),
    }


def budget_range(rows, budget, max_games):
    key = tuple((int(g), round(float(es), 6), round(float(ep), 6), bool(s)) for g, es, ep, s in rows)
    return _range_cached(key, float(budget), int(max_games))


def brute_force(rows, budget, max_games):
    rows = [tuple(r) for r in rows if not r[3]]
    best = (0.0, ())
    for size in range(1, min(max_games, len(rows)) + 1):
        for combo in combinations(rows, size):
            if sum(r[2] for r in combo) <= budget + 1e-9:
                obj = sum(r[1] for r in combo)
                if obj > best[0] + 1e-9:
                    best = (obj, tuple(r[0] for r in combo))
    return {"picks": list(best[1]), "objective": round(best[0], 2)}


def overspend_prob(paid_arrays, budget):
    if not paid_arrays:
        return 0.0
    # each game has its own seed so summing draws row by row is a joint draw
    total = np.sum(np.vstack(paid_arrays), axis=0)
    return float(np.mean(total > budget + 1e-9))
