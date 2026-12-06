import pandas as pd
import pytest
import streamlit as st
from streamlit.testing.v1 import AppTest

import data

APP = str(data.ROOT / "app.py")
DEMO_EVENT = 18494784
DEMO = {"x": 220, "loyalty": 0.5, "care_star": 1.0, "star_high": 0.9, "star_low": 0.5}


def run_app():
    return AppTest.from_file(APP, default_timeout=120).run()


def slider(at, label):
    return next(s for s in at.slider if s.label == label)


def season_table(at):
    return next(d.value for d in at.dataframe if "in plan" in d.value.columns)


def demo_row(at):
    table = season_table(at)
    return table[table["game"].str.contains("Lakers")].iloc[0]


def test_all_tabs_render():
    at = run_app()
    assert not at.exception
    assert [t.label for t in at.tabs] == ["your plan", "one game up close", "compare and what-ifs", "how we checked it"]
    assert len(at.metric) == 4
    assert len(season_table(at)) == 7
    assert at.subheader[0].value.startswith("your plan")
    checks = at.dataframe[-2].value
    assert len(checks) == (12 if data.snapshot_check(data.load_prices())["enough_late"] else 11)
    assert checks.iloc[-1]["result"] == "pass"


def test_cheapest_seat_check_row(monkeypatch):
    monkeypatch.setattr(data, "MIN_LATE_OBS", 1)
    st.cache_data.clear()
    at = run_app()
    st.cache_data.clear()
    assert not at.exception
    checks = at.dataframe[-2].value
    assert list(checks["check"].str.split(".").str[0]) == ["1", "2", "3", "4", "4b"] + [str(i) for i in range(5, 12)]
    assert checks["what this proves"].notna().all()
    assert checks.loc[checks["check"].str.startswith("4b"), "result"].item() == "shown"


@pytest.mark.skipif(not data.BASELINE.exists(), reason="demo profile is pinned on the frozen baseline")
def test_demo_flip():
    at = run_app()
    slider(at, "what would you pay for a regular nuggets game? ($)").set_value(DEMO["x"])
    slider(at, "how big a nuggets fan are you?").set_value(DEMO["loyalty"])
    slider(at, "do star players make a game worth more to you?").set_value(DEMO["care_star"])
    games = data.build_games(data.load_games(), pd.read_csv(data.BASELINE))
    at.selectbox[0].set_value([g.event_id for g in games].index(DEMO_EVENT))
    at.run()
    star = f"star_{DEMO_EVENT}"
    at.slider(key=star).set_value(DEMO["star_high"]).run()
    assert not at.exception
    assert any(w.value.startswith("WAIT") for w in at.warning)
    before = demo_row(at)
    objective_before = at.metric[0].value

    at.slider(key=star).set_value(DEMO["star_low"]).run()
    assert at.error and at.error[0].value.startswith("SKIP")
    after = demo_row(at)
    assert after["verdict"] == "SKIP" and after["in plan"] == ""
    if before["in plan"] == "yes":
        assert at.metric[0].value != objective_before


def budget_warnings(at):
    return [w for w in at.warning if w.value.startswith("budget warning")]


def test_budget_warning():
    at = run_app()
    assert not budget_warnings(at)
    slider(at, "do star players make a game worth more to you?").set_value(1.0)
    next(n for n in at.number_input if n.label == "budget ($)").set_value(350)
    at.run()
    assert not at.exception
    assert budget_warnings(at)
