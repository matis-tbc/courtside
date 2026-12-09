import math
import pytest

import analysis as a
import data
import engine
import optimizer


@pytest.fixture(scope="module")
def setup():
    prices = data.load_prices()
    baseline, _ = data.load_baseline(prices)
    games = data.build_games(data.load_games(), baseline)
    fan, market = engine.Fan(), engine.Market()
    draws = {g.event_id: engine.simulate_game(g.event_id, g.d0, engine.N_DRAWS) for g in games}
    results = [engine.evaluate_game(g, fan, market, 70, draws[g.event_id]) for g in games]
    return games, fan, market, draws, results


def test_courtside_row_matches_the_season_plan(setup):
    games, fan, market, draws, results = setup
    rows = engine.season_rows(results)
    plan = optimizer.plan_season(rows, 600, 4)
    cmp = a.compare_strategies(results, 600, 4)
    assert cmp["courtside"]["objective"] == plan["objective"]
    assert set(cmp) == {label for label, _ in a.STRATEGIES}


def test_strategies_respect_budget_and_cap(setup):
    *_, results = setup
    for budget, cap in ((200, 2), (600, 4), (2000, 7)):
        for s in a.compare_strategies(results, budget, cap).values():
            assert s["spend"] <= budget + 0.005 and s["games"] <= cap


def test_buy_today_never_misses(setup):
    *_, results = setup
    assert a.compare_strategies(results, 2000, 7)["buy every game today"]["missed"] == 0


def test_strategy_plan_drops_losing_games(setup):
    *_, results = setup
    for r in results:
        p = a.strategy_plan(r, "buy today")
        assert p is None or p["es"] > 0


def test_scenarios_run_and_budget_moves_the_plan(setup):
    games, fan, market, draws, _ = setup
    rows = a.run_scenarios(games, a.scenario_list(fan, market, 70, 600, 4),
                           lambda e, d0: draws[e])
    by = {r["scenario"]: r for r in rows}
    assert len(rows) == 8
    assert by["budget $300"]["expected surplus"] <= by["current settings"]["expected surplus"] <= by["budget $900"]["expected surplus"]
    assert by["budget $300"]["expected spend"] <= 300 + 0.005


def test_measured_sigma_adds_a_row(setup):
    games, fan, market, draws, _ = setup
    snap = {"early": {"n": 10, "var": 0.01}, "late": {"n": 5, "var": 0.04}}
    s = a.scenario_list(fan, market, 70, 600, 4, snap)
    assert len(s) == 9 and s[-1][2].sigma_early == pytest.approx(0.1)
    assert a.measured_sigma({}) is None
    live = dict(snap, enough_late=True)
    s = a.scenario_list(fan, market, 70, 600, 4, live)
    assert s[-1][0].startswith("price swings as first assumed")
    assert (s[-1][2].sigma_early, s[-1][2].sigma_late) == (engine.SIGMA_EARLY, engine.SIGMA_LATE)


def test_today_takeaway_wording():
    assert a.today_takeaway({"objective": 267.49}, {"objective": 172.50}) == (
        "following courtside instead of buying every game today keeps $94.99 more value.")
    assert a.today_takeaway({"objective": 100.0}, {"objective": 131.86}) == (
        "following courtside instead of buying every game today keeps $31.86 less value.")
    assert "about the same value (within $0.40)" in a.today_takeaway({"objective": 172.90}, {"objective": 172.50})


def test_backtest_reason_names_what_failed():
    wide = a.backtest_reason({"coverage": 0.95, "mean_log_error": 0.077})
    assert wide.startswith("95.0% of real later prices fell inside the 80% range (rule: 70 to 90%)")
    assert "8.0% above the predicted middle (rule: within 5.1%)" in wide
    assert a.backtest_reason({"coverage": 0.89, "mean_log_error": 0.138}).startswith("real prices ran 14.8% above")
    assert a.backtest_reason({"coverage": 0.60, "mean_log_error": 0.01}).startswith("60.0% of real later prices")
    # just outside the rule must not round to a number that looks inside it
    assert a.backtest_reason({"coverage": 0.903, "mean_log_error": 0.0}).startswith("90.3%")
    assert "below the predicted middle (rule: within 4.9%)" in a.backtest_reason({"coverage": 0.8, "mean_log_error": -0.052})
    assert "predicted middle" not in a.backtest_reason({"coverage": 0.95, "mean_log_error": 0.03})
    assert a.backtest_reason({"coverage": 0.8, "mean_log_error": float("nan")}).startswith("it missed its pass rule")


def test_snapshot_reason_splits_drift_and_swings():
    flat = {"mean": 0.0, "var": 0.01}
    rise = a.snapshot_reason({"early": flat, "late": flat, "implied_decline": 1 - math.exp(0.15)}, 27)
    assert rise.endswith("imply a 16.2% rise: +0% from their average and another +16% from their day-to-day swings")
    down = {"mean": -0.02, "var": 0.0}
    drop = a.snapshot_reason({"early": down, "late": down, "implied_decline": 1 - math.exp(-0.6)}, 27)
    assert "imply a 45.1% drop: -45% from their average" in drop


def test_wait_takeaway_wording():
    ct = {"objective": 253.10, "missed": 0.62}
    assert a.wait_takeaway(ct, {"objective": 260.98, "missed": 0.88}) == (
        "against always waiting it keeps $7.88 less value, but courtside expects 0.26 fewer games lost to sellouts.")
    assert "keeps $20.00 more, and" in a.wait_takeaway(ct, {"objective": 233.10, "missed": 0.88})
    assert "about the same (within $1.10), and" in a.wait_takeaway(ct, {"objective": 254.20, "missed": 0.70})
    assert "-$" not in a.wait_takeaway(ct, {"objective": 300.00, "missed": 0.70})
    assert a.wait_takeaway(ct, {"objective": 233.10, "missed": 0.50}).endswith(
        "keeps $20.00 more, but courtside expects 0.12 more games lost to sellouts.")
    assert "less value, and courtside expects 0.12 more" in a.wait_takeaway(ct, {"objective": 300.00, "missed": 0.50})
    assert "expects 0.00 fewer" in a.wait_takeaway(ct, {"objective": 233.10, "missed": 0.619})


def test_benchmark_line_shows_confidence_and_floor():
    bench = {"recommended": {"es": 34.96, "conf": 0.72}, "always buy today": {"es": -3.46, "conf": 0.40},
             "always buy 1 day out": {"es": 41.07, "conf": 0.61}, "always skip": {"es": 0.0, "conf": None}}
    assert a.benchmark_line(bench, 70) == (
        "recommended $34.96 (works out 72%); always buy today -$3.46 (40%, below your 70% floor); "
        "always buy 1 day out $41.07 (61%, below your 70% floor); always skip $0.00")
    edge = a.benchmark_line({"always buy 1 day out": {"es": 1.0, "conf": 0.6996}}, 70)
    assert "works out 69.9%, below your 70% floor" in edge
    assert a.benchmark_line({"always buy 1 day out": None}, 70) == "always buy 1 day out -"
    assert a.benchmark_line({"always skip": {"es": -0.001, "conf": None}}, 70) == "always skip $0.00"
    for floor, wins in ((29, 1450), (57, 2850), (58, 2900)):
        assert "under" not in a.benchmark_line({"r": {"es": 5.0, "conf": wins / 5000}}, floor)


def test_floor_pct_matches_engine_rule():
    assert a.floor_pct(0.61, 70) == ("61%", True)
    assert a.floor_pct(0.7, 70) == ("70%", False)
    assert a.floor_pct(0.6996, 70) == ("69.9%", True)
    assert a.floor_pct(1450 / 5000, 29) == ("29%", False)


def test_convergence_line_short_and_honest():
    same = [{"n": 1000, "verdict": "WAIT: buy 1 day out"}, {"n": 5000, "verdict": "WAIT: price alert at $158"},
            {"n": 20000, "verdict": "WAIT: buy 1 day out"}]
    assert a.convergence_line(same) == "WAIT with 1,000, 5,000 and 20,000 simulated futures"
    mixed = [dict(same[0]), {"n": 5000, "verdict": "SKIP"}, dict(same[2])]
    assert a.convergence_line(mixed) == "n 1,000: WAIT; n 5,000: SKIP; n 20,000: WAIT"
