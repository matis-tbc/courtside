import numpy as np
import pytest

import optimizer as o

ROWS = [
    (18494783, 40.0, 150.0, False),
    (18494784, 75.0, 260.0, False),
    (18494787, 52.0, 190.0, False),
    (18494788, 0.0, 0.0, True),
    (18494790, 66.0, 280.0, False),
    (18494794, 38.0, 170.0, False),
    (18494795, 58.0, 120.0, False),
]


def test_matches_brute_force():
    for budget in (0, 150, 300, 450, 600, 800, 1200):
        for max_games in (1, 2, 4, 7):
            ip = o.plan_season(ROWS, budget, max_games)
            bf = o.brute_force(ROWS, budget, max_games)
            assert ip["objective"] == pytest.approx(bf["objective"]), (budget, max_games)


def test_skip_never_picked():
    rows = [(g, 999.0, 1.0, s) for g, _, _, s in ROWS]
    assert 18494788 not in o.plan_season(rows, 10_000, 7)["picks"]


def test_objective_never_falls_with_budget():
    objs = [o.plan_season(ROWS, b, 4)["objective"] for b in range(0, 1300, 50)]
    assert all(b >= a for a, b in zip(objs, objs[1:]))


def test_budget_below_every_price_picks_nothing():
    r = o.plan_season(ROWS, 100, 4)
    assert r["picks"] == [] and r["objective"] == 0


def test_respects_limits():
    r = o.plan_season(ROWS, 600, 2)
    assert len(r["picks"]) <= 2 and r["spend"] <= 600


def test_dual_hand_case():
    rows = [(1, 100.0, 200.0, False), (2, 60.0, 200.0, False), (3, 30.0, 200.0, False)]
    assert o.budget_dual(rows, 300, 4) == pytest.approx(0.3)


def test_range_hand_case():
    rows = [(1, 100.0, 200.0, False), (2, 60.0, 200.0, False), (3, 30.0, 200.0, False)]
    r = o.budget_range(rows, 300, 4)
    assert r["dual"] == pytest.approx(0.3)
    assert r["low"] in (200, 210) and r["high"] in (390, 400)
    assert len(r["sweep"]) == 61


def test_overspend_prob():
    a = np.array([100.0, 200.0, 300.0, 0.0])
    b = np.array([100.0, 100.0, 100.0, 100.0])
    assert o.overspend_prob([a, b], 300) == pytest.approx(0.25)
    assert o.overspend_prob([], 300) == 0.0


def test_range_never_goes_below_zero():
    rows = [(1, 100.0, 200.0, False), (2, 60.0, 200.0, False)]
    for budget in (0, 100):
        r = o.budget_range(rows, budget, 4)
        assert r["low"] >= 0 and all(b >= 0 for b, _ in r["sweep"])
        assert not r["low_open"]


def test_constraints_hold_on_every_plan():
    for budget in (0, 150, 450, 800):
        for max_games in (1, 3, 7):
            season = o.plan_season(ROWS, budget, max_games)
            assert o.check_constraints(ROWS, season, budget, max_games)["passed"]


def test_constraint_check_catches_a_bad_plan():
    season = o.plan_season(ROWS, 600, 4)
    bad = {**season, "picks": season["picks"] + [18494788], "spend": 10_000.0}
    r = o.check_constraints(ROWS, bad, 600, 4)
    assert not r["passed"]
    assert not r["tests"]["spend within budget"] and not r["tests"]["no skip game picked"]
