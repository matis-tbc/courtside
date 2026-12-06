import math

import numpy as np
import pytest

import engine as e

GAMES = [
    e.Game(18494783, 9, 168, 0, 0, 0.0),
    e.Game(18494784, 11, 283, 1, 0, 0.9),
    e.Game(18494787, 19, 228, 1, 0, 0.85),
    e.Game(18494788, 20, 241, 1, 0, 0.35),
    e.Game(18494790, 25, 303, 1, 0, 0.9),
    e.Game(18494794, 26, 197, 1, 0, 0.75),
    e.Game(18494795, 28, 153, 1, 1, 0.9),
]
RICH = e.Fan(x=300.0)


def run(game, fan=RICH, market=e.Market(), floor=70, n=e.N_DRAWS):
    return e.evaluate_game(game, fan, market, floor, e.simulate_game(game.event_id, game.d0, n))


def plan(result, name):
    return next(p for p in result["plans"] if p["name"] == name)


def test_same_seed_same_draws():
    a = e.simulate_game(18494784, 11)
    b = e.simulate_game(18494784, 11)
    assert np.array_equal(a.eps, b.eps)
    assert np.array_equal(a.star_u, b.star_u)
    assert np.array_equal(a.haz_u, b.haz_u)
    assert e.seed_for(18494784) == 4820 + 494784


def test_draws_shared_across_value_sliders():
    g = GAMES[1]
    d = e.simulate_game(g.event_id, g.d0)
    r1 = e.evaluate_game(g, e.Fan(x=200), e.Market(), 70, d)
    r2 = e.evaluate_game(g, e.Fan(x=400, loyalty=0.9), e.Market(), 70, d)
    assert np.array_equal(r1["paths"], r2["paths"])
    for p1, p2 in zip(r1["plans"], r2["plans"]):
        assert np.array_equal(p1["paid"], p2["paid"])


@pytest.mark.parametrize("day", [0, 3])
def test_closed_form_mean_price(day):
    g = e.Game(18494795, 28, 153)
    d = e.simulate_game(g.event_id, g.d0)
    col = e.price_paths(g, e.Market(), d)[:, day]
    expected, _, _ = e.expected_price(g, e.Market(), day)
    assert abs(col.mean() - expected) <= 2 * col.std(ddof=1) / math.sqrt(d.n)


def test_mean_decline_over_30_days():
    g = e.Game(18494790, 30, 100.0)
    d = e.simulate_game(g.event_id, g.d0)
    ratio = e.price_paths(g, e.Market(), d)[:, 0] / g.p0
    assert abs(ratio.mean() - (1 - e.DECLINE)) <= 2 * ratio.std(ddof=1) / math.sqrt(d.n)


@pytest.mark.parametrize("game", GAMES, ids=lambda g: str(g.event_id))
def test_fixed_day_plans_match_closed_form(game):
    r = run(game)
    n = e.N_DRAWS
    for p in r["plans"]:
        if p["kind"] == "threshold":
            continue
        k = game.d0 if p["kind"] == "today" else p["arg"]
        cf = e.closed_form(game, RICH, e.Market(), k)
        assert abs(p["es"] - cf["es"]) <= 2 * p["se_es"] + 1e-6, p["name"]
        assert abs(p["ep"] - cf["ep"]) <= 2 * p["paid"].std(ddof=1) / math.sqrt(n) + 1e-6, p["name"]
        se_c = math.sqrt(max(cf["conf"] * (1 - cf["conf"]), 1e-12) / n)
        assert abs(p["conf"] - cf["conf"]) <= 2 * se_c + 1e-9, p["name"]


def test_star_chance_zero_and_one():
    g = GAMES[1]
    d = e.simulate_game(g.event_id, g.d0)
    v0, v1 = e.value_parts(g, RICH, e.Market())
    assert v1 > v0
    assert np.all(e.value(e.Game(g.event_id, g.d0, g.p0, 1, 0, 0.0), RICH, e.Market(), d) == v0)
    assert np.all(e.value(e.Game(g.event_id, g.d0, g.p0, 1, 0, 1.0), RICH, e.Market(), d) == v1)


@pytest.mark.parametrize("field,lo,hi", [
    ("x", 150.0, 350.0),
    ("loyalty", 0.1, 0.9),
    ("care_star", 0.0, 1.0),
    ("care_promo", 0.0, 1.0),
])
def test_value_sliders_never_lower_es(field, lo, hi):
    g = GAMES[6]
    d = e.simulate_game(g.event_id, g.d0)
    low = e.evaluate_game(g, e.Fan(**{field: lo}), e.Market(), 70, d)
    high = e.evaluate_game(g, e.Fan(**{field: hi}), e.Market(), 70, d)
    for a, b in zip(low["plans"], high["plans"]):
        assert b["es"] >= a["es"] - 1e-9


def test_travel_lowers_value():
    g = GAMES[6]
    d = e.simulate_game(g.event_id, g.d0)
    a = e.evaluate_game(g, e.Fan(travel=0), e.Market(), 70, d)
    b = e.evaluate_game(g, e.Fan(travel=50), e.Market(), 70, d)
    assert b["plans"][0]["es"] < a["plans"][0]["es"]


def test_d0_one_buy_today_only_and_never_misses():
    g = e.Game(18494783, 1, 150.0)
    r = run(g)
    assert [p["name"] for p in r["plans"]] == ["buy today"]
    assert r["plans"][0]["miss"] == 0
    v = r["value"]
    assert r["plans"][0]["conf"] == pytest.approx(np.mean(v > 150.0))


def test_d0_two_buy_at_one_late_risk():
    g = e.Game(18494783, 2, 150.0)
    miss = plan(run(g), "buy 1 day out")["miss"]
    assert abs(miss - (1 - math.sqrt(0.85))) <= 0.015


def test_daily_risk_buy_at_seven_from_eleven():
    g = e.Game(18494784, 11, 283.0)
    miss = plan(run(g), "buy 7 days out")["miss"]
    assert abs(miss - (1 - 0.995 ** 4)) <= 0.006
    assert e.survival(11, 7, e.Market()) == pytest.approx(0.995 ** 4)


def test_survival_formula():
    m = e.Market()
    h = 1 - math.sqrt(0.85)
    assert e.survival(20, 1, m) == pytest.approx(0.995 ** 17 * (1 - h) ** 2)
    assert e.survival(20, 20, m) == 1.0
    assert e.survival(5, 2, m) == pytest.approx(0.995 ** 2 * (1 - h))


def test_threshold_hit_on_fired_day_is_a_miss():
    g = e.Game(1, 4, 100.0)
    m = e.Market(daily_risk=0.5, late_risk=0.0, decline=0.0, sigma_early=0.01, sigma_late=0.01)
    eps = np.zeros((2, 4))
    eps[:, 3] = -100.0
    haz = np.ones((2, 4))
    haz[0, 3] = 0.0
    d = e.Draws(eps, np.ones(2), haz)
    paths = e.price_paths(g, m, d)
    fired = e.fired_days(g, m, d)
    price, attend, k = e.plan_outcomes(g, m, d, paths, fired, "threshold", 0.9)
    assert list(k) == [3, 3]
    assert list(attend) == [False, True]


def test_threshold_falls_back_to_one_day_out():
    g = e.Game(1, 4, 100.0)
    m = e.Market(daily_risk=0.0, late_risk=0.0, decline=0.0, sigma_early=0.01, sigma_late=0.01)
    d = e.Draws(np.full((1, 4), 5.0), np.ones(1), np.ones((1, 4)))
    paths = e.price_paths(g, m, d)
    price, attend, k = e.plan_outcomes(g, m, d, paths, e.fired_days(g, m, d), "threshold", 0.9)
    assert k[0] == 1 and price[0] == paths[0, 1] and attend[0]


def test_later_plan_within_two_se_keeps_incumbent():
    g = e.Game(18494787, 19, 228.0)
    flat = e.Market(decline=0.0, sigma_early=0.001, sigma_late=0.001, late_risk=0.0, daily_risk=0.0)
    r = run(g, fan=e.Fan(x=400), market=flat)
    assert r["verdict"] == "BUY NOW"
    assert r["w"] is None


def test_negative_es_above_floor_is_skip():
    g = e.Game(18494783, 1, 280.0, star_g=1, promo_g=0, p_star=0.75)
    fan = e.Fan(x=50.0, loyalty=0.5, care_star=1.0, care_promo=0.0, travel=0.0)
    m = e.Market(c_star=5.0)
    v0, v1 = e.value_parts(g, fan, m)
    assert (v0, v1) == (50.0, 300.0)
    r = run(g, fan=fan, market=m, n=20000)
    p = r["plans"][0]
    assert p["conf"] == pytest.approx(0.75, abs=0.02)
    assert p["conf"] >= 0.70
    assert p["es"] == pytest.approx(-42.5, abs=3)
    assert not p["eligible"]
    assert r["verdict"] == "SKIP"


def test_floor_zero_picks_max_es():
    g = e.Game(18494795, 28, 153.0)
    r = run(g, fan=e.Fan(x=250), floor=0)
    best = max((p for p in r["plans"] if p["es"] > 0), key=lambda p: p["es"])
    assert r["rec"] is not None
    assert best["es"] - r["rec"]["es"] <= 2 * best["se_es"]


def test_floor_zero_all_negative_is_skip():
    g = e.Game(18494784, 11, 600.0)
    r = run(g, fan=e.Fan(x=100), floor=0)
    assert all(p["es"] <= 0 for p in r["plans"])
    assert r["verdict"] == "SKIP"


@pytest.mark.parametrize("d0", [0, -1, 31])
def test_d0_outside_window_excluded(d0):
    with pytest.raises(ValueError):
        run(e.Game(18494783, d0, 150.0))
    with pytest.raises(ValueError):
        e.closed_form(e.Game(18494783, d0, 150.0), RICH, e.Market(), 1)


def test_wait_verdict_reports_w():
    g = e.Game(18494795, 28, 153.0)
    r = run(g, fan=e.Fan(x=250))
    assert r["verdict"].startswith("WAIT")
    assert r["w"] == pytest.approx(r["rec"]["es"] - r["plans"][0]["es"])


def test_threshold_row_follows_the_rule():
    for x in (180, 220, 260, 300):
        for g in GAMES:
            r = run(g, fan=e.Fan(x=float(x)))
            th = [p for p in r["plans"] if p["kind"] == "threshold"]
            if r["rec"] is not None and r["rec"]["kind"] == "threshold":
                assert r["threshold_row"] is r["rec"]
            elif any(p["eligible"] for p in th):
                assert r["threshold_row"] is e.pick_plan(th)
            elif th:
                assert r["threshold_row"] is max(th, key=lambda p: p["es"])


def test_convergence_compares_verdict_kind():
    assert e.verdict_kind("WAIT: buy 1 day out") == e.verdict_kind("WAIT: buy about 7 days out")
    assert e.verdict_kind("BUY NOW") != e.verdict_kind("SKIP")


def test_closed_form_summary_rule():
    ok = [{"z": [0.5, 1.0, 1.5]}] * 10 + [{"z": [2.5, 0.1, 0.1]}]
    assert e.closed_form_summary(ok)["passed"]
    assert not e.closed_form_summary(ok + [{"z": [4.5, 0.0, 0.0]}])["passed"]
    assert not e.closed_form_summary([{"z": [2.5, 2.5, 0.1]}] * 5)["passed"]


def test_mean_price_check_skips_days_past_today():
    rows = e.check_mean_price(e.Game(18494783, 2, 150.0), e.Market())
    assert [r["day"] for r in rows] == [0]


def test_benchmarks_carry_value_and_confidence():
    plans = [{"name": "buy today", "es": -3.0, "conf": 0.4}, {"name": "buy 1 day out", "es": 41.0, "conf": 0.61}]
    b = e.benchmarks({"plans": plans, "rec": None})
    assert b["recommended"] == {"es": 0.0, "conf": None}
    assert b["always buy 1 day out"] == {"es": 41.0, "conf": 0.61}
    assert e.benchmarks({"plans": plans[:1], "rec": plans[0]})["always buy 1 day out"] is None
