import math
from dataclasses import dataclass, field, replace

import numpy as np
from scipy.stats import norm

A_L = 0.4
C_STAR = 0.5
C_PROMO = 0.15
DECLINE = 0.35
LATE_SHARE = 0.6
SIGMA_EARLY = 0.04
SIGMA_LATE = 0.08
LATE_RISK = 0.15
DAILY_RISK = 0.005
HORIZON = 30
LATE_DAYS = 3
N_DRAWS = 5000
SEED_BASE = 4820
FIXED_DAYS = (14, 7, 3, 1)
THRESHOLDS = (0.9, 0.8, 0.7)
SE_MULT = 2.0


@dataclass(frozen=True)
class Fan:
    x: float = 200.0
    loyalty: float = 0.5
    care_star: float = 0.5
    care_promo: float = 0.5
    travel: float = 20.0


@dataclass(frozen=True)
class Market:
    decline: float = DECLINE
    late_share: float = LATE_SHARE
    sigma_early: float = SIGMA_EARLY
    sigma_late: float = SIGMA_LATE
    late_risk: float = LATE_RISK
    daily_risk: float = DAILY_RISK
    a_l: float = A_L
    c_star: float = C_STAR
    c_promo: float = C_PROMO


@dataclass(frozen=True)
class Game:
    event_id: int
    d0: int
    p0: float
    star_g: int = 0
    promo_g: int = 0
    p_star: float = 0.0
    opponent: str = ""
    star_name: str = ""
    local_date: str = ""


@dataclass
class Draws:
    eps: np.ndarray
    star_u: np.ndarray
    haz_u: np.ndarray
    n: int = field(init=False)
    d0: int = field(init=False)

    def __post_init__(self):
        self.n, self.d0 = self.eps.shape


def seed_for(event_id):
    return SEED_BASE + int(event_id) % 10**6


def simulate_game(event_id, d0, n=N_DRAWS):
    rng = np.random.default_rng(seed_for(event_id))
    eps = rng.standard_normal((n, d0))
    star_u = rng.random(n)
    haz_u = rng.random((n, d0))
    return Draws(eps, star_u, haz_u)


def step_params(market):
    # index s is the step from day s to day s-1, index 0 unused
    sigma = np.zeros(HORIZON + 1)
    sigma[1:LATE_DAYS + 1] = market.sigma_late
    sigma[LATE_DAYS + 1:] = market.sigma_early
    total = math.log(1 - market.decline) - 0.5 * float(np.sum(sigma[1:] ** 2))
    mu = np.zeros(HORIZON + 1)
    mu[1:LATE_DAYS + 1] = market.late_share * total / LATE_DAYS
    mu[LATE_DAYS + 1:] = (1 - market.late_share) * total / (HORIZON - LATE_DAYS)
    return mu, sigma


def daily_hazard(market):
    h = np.zeros(HORIZON + 1)
    h[LATE_DAYS:] = market.daily_risk
    h[1:LATE_DAYS] = 1 - math.sqrt(1 - market.late_risk)
    return h


def survival(d0, k, market):
    h = daily_hazard(market)
    return float(np.prod([1 - h[d] for d in range(k, d0)]))


def price_paths(game, market, draws):
    mu, sigma = step_params(market)
    d0 = game.d0
    # eps column s-1 drives step s to s-1, price column d is d days out
    steps = mu[1:d0 + 1] + sigma[1:d0 + 1] * draws.eps
    cum = np.cumsum(steps[:, ::-1], axis=1)[:, ::-1]
    logp = np.empty((draws.n, d0 + 1))
    logp[:, d0] = math.log(game.p0)
    logp[:, :d0] = math.log(game.p0) + cum
    return np.exp(logp)


def value_parts(game, fan, market):
    base = 1 + market.a_l * (fan.loyalty - 0.5) + market.c_promo * fan.care_promo * game.promo_g
    v0 = fan.x * base - fan.travel
    v1 = fan.x * (base + market.c_star * fan.care_star * game.star_g) - fan.travel
    return v0, v1


def value(game, fan, market, draws):
    v0, v1 = value_parts(game, fan, market)
    return np.where(draws.star_u < game.p_star, v1, v0)


def fired_days(game, market, draws):
    # column d is the hazard at the start of day d, today never fires
    return draws.haz_u < daily_hazard(market)[:game.d0]


def plan_outcomes(game, market, draws, paths, fired, kind, arg):
    n, d0 = draws.n, game.d0
    if kind == "today":
        return paths[:, d0], np.ones(n, dtype=bool), np.full(n, d0)
    if kind == "day":
        k = arg
        attend = ~fired[:, k:d0].any(axis=1)
        return paths[:, k], attend, np.full(n, k)
    t = arg * game.p0
    window = paths[:, 1:d0]
    hit = window <= t
    any_hit = hit.any(axis=1)
    # highest day index at or below the threshold, scanning down from yesterday
    last_hit = d0 - 1 - np.argmax(hit[:, ::-1], axis=1)
    k = np.where(any_hit, last_hit, 1)
    price = paths[np.arange(n), k]
    fired_from_k = np.cumsum(fired[:, ::-1], axis=1)[:, ::-1]
    attend = fired_from_k[np.arange(n), k] == 0
    return price, attend, k


def candidate_plans(d0):
    plans = [("buy today", "today", None)]
    if d0 <= 1:
        return plans
    plans += [(f"buy {k} days out" if k > 1 else "buy 1 day out", "day", k) for k in FIXED_DAYS if k < d0]
    plans += [(f"threshold {int(round(t * 100))}%", "threshold", t) for t in THRESHOLDS]
    return plans


def pick_plan(plans):
    # earliest eligible plan, replaced only by one better by more than 2 paired se
    rec = None
    for p in plans:
        if not p["eligible"]:
            continue
        if rec is None:
            rec = p
            continue
        diff = p["surplus"] - rec["surplus"]
        if p["es"] - rec["es"] > SE_MULT * float(diff.std(ddof=1) / math.sqrt(len(diff))):
            rec = p
    return rec


def check_d0(d0):
    if d0 <= 0 or d0 > HORIZON:
        raise ValueError(f"d0 {d0} outside 1 to {HORIZON}")


def evaluate_game(game, fan, market, floor, draws):
    check_d0(game.d0)
    paths = price_paths(game, market, draws)
    fired = fired_days(game, market, draws)
    v = value(game, fan, market, draws)
    n = draws.n
    floor_p = floor / 100.0
    plans = []
    for name, kind, arg in candidate_plans(game.d0):
        price, attend, buy_day = plan_outcomes(game, market, draws, paths, fired, kind, arg)
        surplus = np.where(attend, v - price, 0.0)
        paid = np.where(attend, price, 0.0)
        conf = float(np.mean(attend & (v > price)))
        se_conf = math.sqrt(max(conf * (1 - conf), 0.0) / n)
        es = float(surplus.mean())
        plans.append({
            "name": name,
            "kind": kind,
            "arg": arg,
            "es": es,
            "ep": float(paid.mean()),
            "conf": conf,
            "miss": float(1 - attend.mean()),
            "se_es": float(surplus.std(ddof=1) / math.sqrt(n)),
            "eligible": conf >= floor_p and es > 0,
            "borderline": abs(conf - floor_p) <= SE_MULT * se_conf,
            "surplus": surplus,
            "paid": paid,
            "buy_day": buy_day,
        })
    rec = pick_plan(plans)
    thresholds = [p for p in plans if p["kind"] == "threshold"]
    if rec is not None and rec["kind"] == "threshold":
        threshold_row = rec
    else:
        threshold_row = pick_plan(thresholds) or max(thresholds, key=lambda p: p["es"], default=None)
    today = plans[0]
    if rec is None:
        verdict, w = "SKIP", None
        borderline = any(p["borderline"] and p["es"] > 0 for p in plans)
    elif rec["kind"] == "today":
        verdict, w, borderline = "BUY NOW", None, rec["borderline"]
    else:
        if rec["kind"] == "day":
            verdict = f"WAIT: buy about {rec['arg']} days out" if rec["arg"] > 1 else "WAIT: buy 1 day out"
        else:
            verdict = f"WAIT: buy the first day it's at or below ${rec['arg'] * game.p0:,.0f}, or 1 day out at the latest"
        w = rec["es"] - today["es"]
        borderline = rec["borderline"]
    return {
        "game": game,
        "plans": plans,
        "rec": rec,
        "verdict": verdict,
        "w": w,
        "borderline": borderline,
        "today_eligible": today["eligible"],
        "threshold_row": threshold_row,
        "value": v,
        "paths": paths,
    }


def expected_price(game, market, k):
    mu, sigma = step_params(market)
    m = float(np.sum(mu[k + 1:game.d0 + 1]))
    s2 = float(np.sum(sigma[k + 1:game.d0 + 1] ** 2))
    return game.p0 * math.exp(m + 0.5 * s2), m, s2


def closed_form(game, fan, market, k):
    check_d0(game.d0)
    ep_k, m, s2 = expected_price(game, market, k)
    s_k = survival(game.d0, k, market)
    v0, v1 = value_parts(game, fan, market)
    p = game.p_star
    ev = p * v1 + (1 - p) * v0

    def sat(vb):
        if vb <= 0:
            return 0.0
        if s2 == 0:
            return 1.0 if vb > game.p0 else 0.0
        return float(norm.cdf((math.log(vb) - math.log(game.p0) - m) / math.sqrt(s2)))

    return {
        "es": s_k * (ev - ep_k),
        "ep": s_k * ep_k,
        "conf": s_k * (p * sat(v1) + (1 - p) * sat(v0)),
        "survival": s_k,
        "mean_price": ep_k,
    }


def with_market(market, **changes):
    return replace(market, **changes)


def evaluate_all(games, fan, market, floor, n=N_DRAWS):
    return [evaluate_game(g, fan, market, floor, simulate_game(g.event_id, g.d0, n)) for g in games]


def season_rows(results):
    # rounded to the cent so the app and the excel check solve the same ip
    rows = []
    for r in results:
        rec = r["rec"]
        es = round(rec["es"], 2) if rec else 0.0
        ep = round(rec["ep"], 2) if rec else 0.0
        rows.append((r["game"].event_id, es, ep, rec is None))
    return rows


def check_mean_price(game, market, days=(0, 3), n=N_DRAWS):
    paths = price_paths(game, market, simulate_game(game.event_id, game.d0, n))
    rows = []
    for d in [d for d in days if d < game.d0]:
        col = paths[:, d]
        expected, _, _ = expected_price(game, market, d)
        se = float(col.std(ddof=1) / math.sqrt(n))
        rows.append({"day": d, "simulated": float(col.mean()), "closed_form": expected, "se": se,
                     "passed": bool(abs(col.mean() - expected) <= SE_MULT * se)})
    return rows


def check_decline(market, n=N_DRAWS):
    g = Game(0, HORIZON, 100.0)
    ratio = price_paths(g, market, simulate_game(g.event_id, g.d0, n))[:, 0] / g.p0
    decline = float(1 - ratio.mean())
    se = float(ratio.std(ddof=1) / math.sqrt(n))
    return {"simulated": decline, "input": market.decline, "se": se,
            "passed": bool(abs(decline - market.decline) <= SE_MULT * se),
            "in_published_range": 0.2 <= market.decline <= 0.5}


def check_closed_form(result, fan, market):
    g = result["game"]
    rows = []
    for p in result["plans"]:
        if p["kind"] == "threshold":
            continue
        n = len(p["paid"])
        k = g.d0 if p["kind"] == "today" else p["arg"]
        cf = closed_form(g, fan, market, k)
        se_ep = float(p["paid"].std(ddof=1) / math.sqrt(n))
        se_c = math.sqrt(max(cf["conf"] * (1 - cf["conf"]), 1e-12) / n)
        z = [abs(a - b) / se if se > 1e-9 else (0.0 if abs(a - b) < 1e-6 else math.inf)
             for a, b, se in ((p["es"], cf["es"], p["se_es"]), (p["ep"], cf["ep"], se_ep),
                              (p["conf"], cf["conf"], se_c))]
        rows.append({"game": g.event_id, "plan": p["name"], "es_sim": p["es"], "es_closed": cf["es"],
                     "ep_sim": p["ep"], "ep_closed": cf["ep"], "conf_sim": p["conf"],
                     "conf_closed": cf["conf"], "z": z})
    return rows


def closed_form_summary(rows, min_share=0.9, hard_limit=4.0):
    # many 2 se comparisons miss by chance, a real bias shows as a large z
    zs = [z for r in rows for z in r["z"]]
    within = sum(z <= SE_MULT for z in zs)
    worst = max(zs, default=0.0)
    return {"within": within, "total": len(zs), "worst_z": worst,
            "passed": bool(zs) and within / len(zs) >= min_share and worst <= hard_limit}


def _es_conf(plan):
    return None if plan is None else {"es": plan["es"], "conf": plan["conf"]}


def benchmarks(result):
    by_name = {p["name"]: p for p in result["plans"]}
    return {
        "recommended": _es_conf(result["rec"]) or {"es": 0.0, "conf": None},
        "always buy today": _es_conf(by_name["buy today"]),
        "always buy 1 day out": _es_conf(by_name.get("buy 1 day out")),
        "always skip": {"es": 0.0, "conf": None},
    }


def convergence(game, fan, market, floor, sizes=(1000, 5000, 20000)):
    rows = []
    for n in sizes:
        r = evaluate_game(game, fan, market, floor, simulate_game(game.event_id, game.d0, n))
        rows.append({"n": n, "verdict": r["verdict"], "es": r["rec"]["es"] if r["rec"] else 0.0})
    return {"rows": rows, "passed": verdict_kind(rows[-1]["verdict"]) == verdict_kind(rows[-2]["verdict"])}


def verdict_kind(verdict):
    return verdict.split(":")[0]


def with_game(game, **changes):
    return replace(game, **changes)
