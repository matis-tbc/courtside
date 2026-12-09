import math
from dataclasses import replace

import engine
import optimizer

STRATEGIES = [
    ("courtside", None),
    ("buy every game today", "buy today"),
    ("always wait to 1 day out", "buy 1 day out"),
]


def strategy_plan(result, plan_name):
    if plan_name is None:
        return result["rec"]
    by_name = {p["name"]: p for p in result["plans"]}
    plan = by_name.get(plan_name, by_name["buy today"])
    # a simple strategy still never buys a game it expects to lose money on
    return plan if plan["es"] > 0 else None


def plan_rows(results, plans):
    return [(r["game"].event_id, round(p["es"], 2) if p else 0.0, round(p["ep"], 2) if p else 0.0, p is None)
            for r, p in zip(results, plans)]


def season_summary(results, plans, budget, max_games):
    rows = plan_rows(results, plans)
    season = optimizer.plan_season(rows, budget, max_games)
    picked = [p for r, p in zip(results, plans) if r["game"].event_id in season["picks"]]
    return {
        "picks": season["picks"],
        "objective": season["objective"],
        "spend": season["spend"],
        "games": len(picked),
        "missed": sum(p["miss"] for p in picked),
        "over": optimizer.overspend_prob([p["paid"] for p in picked], budget),
        "min_conf": min((p["conf"] for p in picked), default=None),
        "dual": optimizer.budget_dual(rows, budget, max_games),
    }


def compare_strategies(results, budget, max_games):
    return {label: season_summary(results, [strategy_plan(r, name) for r in results], budget, max_games)
            for label, name in STRATEGIES}


def measured_sigma(snapshot):
    early, late = snapshot.get("early"), snapshot.get("late")
    if not early or not late or not early.get("n") or not late.get("n"):
        return None
    return math.sqrt(early["var"]), math.sqrt(late["var"])


def scenario_list(fan, market, floor, budget, max_games, snapshot=None):
    half, more = round(budget * 0.5), round(budget * 1.5)
    out = [
        ("current settings", fan, market, floor, budget, max_games),
        (f"budget ${half:,}", fan, market, floor, half, max_games),
        (f"budget ${more:,}", fan, market, floor, more, max_games),
        ("price decline 20%", fan, engine.with_market(market, decline=0.20), floor, budget, max_games),
        ("price decline 50%", fan, engine.with_market(market, decline=0.50), floor, budget, max_games),
        ("confidence floor 50%", fan, market, 50, budget, max_games),
        ("confidence floor 90%", fan, market, 90, budget, max_games),
        ("star-focused fan, $350 budget", replace(fan, care_star=1.0), market, floor, 350, max_games),
    ]
    sig = measured_sigma(snapshot or {})
    if sig and (snapshot or {}).get("enough_late"):
        out.append((f"price swings as first assumed ({engine.SIGMA_EARLY:.2f} / {engine.SIGMA_LATE:.2f})", fan,
                    engine.with_market(market, sigma_early=engine.SIGMA_EARLY, sigma_late=engine.SIGMA_LATE),
                    floor, budget, max_games))
    elif sig:
        out.append((f"price swings as measured so far ({sig[0]:.2f} / {sig[1]:.2f})",
                    fan, engine.with_market(market, sigma_early=sig[0], sigma_late=sig[1]), floor, budget, max_games))
    return out


def today_takeaway(courtside, today):
    gain = courtside["objective"] - today["objective"]
    if abs(gain) < 0.02 * max(courtside["objective"], 1):
        return f"following courtside instead of buying every game today gives about the same value (within ${abs(gain):,.2f})."
    more = "more" if gain > 0 else "less"
    return f"following courtside instead of buying every game today keeps ${abs(gain):,.2f} {more} value."


def backtest_reason(bt):
    # same pass rule as data.backtest: coverage 70 to 90%, log error within 0.05
    parts = []
    cov, mle = bt["coverage"], bt["mean_log_error"]
    if math.isfinite(cov) and not 0.70 <= cov <= 0.90:
        parts.append(f"{cov:.1%} of real later prices fell inside the 80% range (rule: 70 to 90%)")
    if math.isfinite(mle) and abs(mle) > 0.05:
        side = "above" if mle > 0 else "below"
        limit = abs(math.expm1(0.05 if side == "above" else -0.05))
        parts.append(f"real prices ran {abs(math.expm1(mle)):.1%} {side} the predicted middle (rule: within {limit:.1%})")
    return ", and ".join(parts) or "it missed its pass rule (70 to 90% inside the 80% range, mean log error within 0.05)"


def snapshot_reason(sc, early_steps):
    # data.snapshot_check's 30-day change is drift plus half the variance
    e, l = sc["early"], sc["late"]
    drift = math.expm1(early_steps * e["mean"] + engine.LATE_DAYS * l["mean"])
    swing = math.expm1(0.5 * (early_steps * e["var"] + engine.LATE_DAYS * l["var"]))
    move = -sc["implied_decline"]
    return (f"the rule needs a 20 to 50% drop or one within 10 points of our assumed drop, and the median's daily changes "
            f"imply a {abs(move):.1%} {'rise' if move > 0 else 'drop'}: {drift:+.0%} from their average and "
            f"another {swing:+.0%} from their day-to-day swings")


def wait_takeaway(courtside, wait):
    gap = courtside["objective"] - wait["objective"]
    fewer = round(wait["missed"] - courtside["missed"], 2) + 0.0
    same = abs(gap) < 0.02 * max(courtside["objective"], 1)
    if same:
        head = f"against always waiting the value is about the same (within ${abs(gap):,.2f})"
    elif gap > 0:
        head = f"against always waiting it keeps ${gap:,.2f} more"
    else:
        head = f"against always waiting it keeps ${-gap:,.2f} less value"
    tail = f"{fewer:.2f} fewer" if fewer >= 0 else f"{-fewer:.2f} more"
    joint = ", but" if not same and (gap < 0) != (fewer < 0) else ", and"
    return f"{head}{joint} courtside expects {tail} games lost to sellouts."


def floor_pct(conf, floor):
    under = conf < floor / 100
    if under and round(conf * 100) >= floor:
        return f"{math.floor(conf * 1000) / 10:.1f}%", under
    return f"{conf:.0%}", under


def benchmark_line(bench, floor):
    parts = []
    for name, b in bench.items():
        if b is None:
            parts.append(f"{name} -")
            continue
        es = round(b["es"], 2) + 0.0
        value = f"-${-es:,.2f}" if es < 0 else f"${es:,.2f}"
        if b["conf"] is None:
            parts.append(f"{name} {value}")
            continue
        pct, under = floor_pct(b["conf"], floor)
        lead = "" if any("works out" in x for x in parts) else "works out "
        parts.append(f"{name} {value} ({lead}{pct}" + (f", below your {floor:.0f}% floor)" if under else ")"))
    return "; ".join(parts)


def convergence_line(rows):
    kinds = [engine.verdict_kind(r["verdict"]) for r in rows]
    if len(set(kinds)) == 1:
        sizes = ", ".join(f"{r['n']:,}" for r in rows[:-1]) + f" and {rows[-1]['n']:,}"
        return f"{kinds[0]} with {sizes} simulated futures"
    return "; ".join(f"n {r['n']:,}: {k}" for r, k in zip(rows, kinds))


def run_scenarios(games, scenarios, draws_fn):
    rows = []
    for label, fan, market, floor, budget, max_games in scenarios:
        results = [engine.evaluate_game(g, fan, market, floor, draws_fn(g.event_id, g.d0)) for g in games]
        s = season_summary(results, [r["rec"] for r in results], budget, max_games)
        names = [r["game"].opponent for r in results if r["game"].event_id in s["picks"]]
        verdicts = [r["verdict"].split(":")[0] for r in results]
        rows.append({
            "scenario": label,
            "buy now / wait / skip": f"{verdicts.count('BUY NOW')} / {verdicts.count('WAIT')} / {verdicts.count('SKIP')}",
            "games picked": ", ".join(names) if names else "none",
            "expected surplus": s["objective"],
            "expected spend": s["spend"],
            "budget shadow price": round(s["dual"], 2),
            "chance over budget": round(s["over"], 3),
        })
    return rows
