import json
import math
from datetime import datetime, timedelta, timezone

import pandas as pd
import pytest

import data
import engine
import fetch_prices


def record(event_id, local, utc_start, scraped, median, listings=100):
    return {
        "eventId": event_id,
        "startDateTimeLocal": local,
        "startDateTimeUtc": utc_start,
        "scrapedAt": scraped,
        "medianPrice": median,
        "lowestPrice": None if median is None else median / 2,
        "averagePrice": None if median is None else median * 1.2,
        "listingCount": listings,
    }


def test_days_out_uses_denver_date():
    rows = data.price_rows([record(1, "2026-12-28T20:30:00", "2026-12-29T03:30:00", "2026-12-08T05:30:00Z", 200)])
    assert rows[0]["local_date"] == "2026-12-28"
    assert rows[0]["days_out"] == 21


def test_records_after_tipoff_dropped():
    rows = data.price_rows([
        record(1, "2026-12-01T19:00:00", "2026-12-02T02:00:00", "2026-12-02T03:00:00Z", 50),
        record(2, "2026-12-01T19:00:00", "2026-12-02T02:00:00", "2026-12-02T01:00:00Z", 50),
        record(3, "2026-12-01T19:00:00", "2026-12-02T02:00:00", "2026-12-02T01:00:00Z", None),
    ])
    assert [r["event_id"] for r in rows] == [2]


def test_build_prices_keeps_table_without_snapshots(tmp_path):
    out = tmp_path / "prices.csv"
    out.write_text("kept")
    with pytest.raises(SystemExit):
        data.build_prices(tmp_path / "none", out=out)
    assert out.read_text() == "kept"


def test_build_prices_dedupes_by_run_and_event(tmp_path):
    rec = record(7, "2026-12-19T19:00:00", "2026-12-20T02:00:00", "2026-12-08T16:00:00Z", 300)
    (tmp_path / "2026-12-08T1600Z_run-aaa.json").write_text(json.dumps([rec, rec]))
    (tmp_path / "2026-12-09T1600Z_run-bbb.json").write_text(json.dumps([dict(rec, scrapedAt="2026-12-09T16:00:00Z")]))
    df = data.build_prices(tmp_path, out=None)
    assert len(df) == 2
    assert list(df.columns) == data.PRICE_COLS


def baseline_fixture():
    return pd.DataFrame({"event_id": [18494783, 18494784], "median": [170.0, 290.0]})


def games_fixture(extra=()):
    rows = [
        (18494783, "2026-12-17", "Atlanta Hawks", 0, "", 0.0, 0, "2026-12-01"),
        (18494784, "2026-12-19", "Los Angeles Lakers", 1, "Luka Doncic", 0.9, 0, "2026-12-01"),
        *extra,
    ]
    cols = ["event_id", "local_date", "opponent", "star_g", "star_name", "p_star_default", "promo_g", "source_date"]
    return pd.DataFrame(rows, columns=cols)


def test_build_games_joins_and_sets_d0():
    games = data.build_games(games_fixture(), baseline_fixture())
    assert [(g.event_id, g.d0, g.p0) for g in games] == [(18494783, 9, 170.0), (18494784, 11, 290.0)]
    over = data.build_games(games_fixture(), baseline_fixture(), p_star={18494784: 0.2})
    assert over[1].p_star == 0.2


def test_unmatched_event_raises():
    extra = [(99, "2026-12-20", "Nobody", 0, "", 0.0, 0, "2026-12-01")]
    with pytest.raises(KeyError):
        data.build_games(games_fixture(extra), baseline_fixture())


def test_games_csv_matches_schema():
    g = data.load_games()
    assert len(g) == 7 and g["event_id"].is_unique
    assert g["p_star_default"].between(0, 1).all()


def fixture_prices(daily_early, daily_late, n_games=3):
    rows = []
    t0 = datetime(2026, 12, 1, 16, tzinfo=timezone.utc)
    for g in range(n_games):
        local = (t0 + timedelta(days=10 + g)).date()
        price = 200.0
        for day in range(0, 10 + g):
            t = t0 + timedelta(days=day)
            d = (local - t.date()).days
            rows.append({
                "event_id": g, "local_date": local.isoformat(),
                "scraped_at": t.strftime("%Y-%m-%dT%H:%M:%SZ"), "days_out": d,
                "median": price, "lowest": 1, "average": 1, "listings": 100,
            })
            price *= math.exp(daily_late if d <= 3 else daily_early)
    return pd.DataFrame(rows)


def test_mean_decline_estimator_on_fixture():
    p = fixture_prices(math.log(0.99), math.log(0.9))
    r = data.snapshot_check(p)
    assert r["early"]["mean"] == pytest.approx(math.log(0.99))
    assert r["late"]["mean"] == pytest.approx(math.log(0.9))
    assert r["early"]["var"] == pytest.approx(0, abs=1e-12)
    assert r["late"]["n"] == 6
    expected = 1 - math.exp(27 * math.log(0.99) + 3 * math.log(0.9))
    assert r["implied_decline"] == pytest.approx(expected)
    assert not r["enough_late"]


def test_gaps_over_36_hours():
    p = pd.DataFrame({"scraped_at": ["2026-12-01T16:00:00Z", "2026-12-02T16:00:00Z", "2026-12-04T16:00:00Z"]})
    gaps = data.find_gaps(p)
    assert len(gaps) == 1 and gaps[0][0].day == 2


def test_backtest_coverage_on_fixture():
    m = engine.Market()
    mu, sigma = engine.step_params(m)
    rows = []
    for i, z in enumerate([-3.0, -1.0, 0.0, 0.5, 1.0, 3.0]):
        d_a, d_b = 20, 13
        center = math.log(200) + mu[d_b + 1:d_a + 1].sum()
        s = math.sqrt((sigma[d_b + 1:d_a + 1] ** 2).sum())
        for day, d, med in (("2026-12-01T16:00:00Z", d_a, 200.0), ("2026-12-08T16:00:00Z", d_b, math.exp(center + z * s))):
            rows.append({"event_id": i, "local_date": "2026-12-21", "scraped_at": day, "days_out": d,
                         "median": med, "lowest": 1, "average": 1, "listings": 1})
    r = data.backtest(pd.DataFrame(rows), m, start="2026-12-01", end="2026-12-08")
    assert r["n"] == 6
    assert r["coverage"] == pytest.approx(4 / 6)
    assert not r["passed"]


def test_export_baseline_inputs(tmp_path):
    g = engine.Game(18494795, 28, 153.0, 1, 1, 0.9, "Phoenix Suns", "Devin Booker", "2027-01-05")
    res = engine.evaluate_all([g], engine.Fan(x=250), engine.Market(), 70)
    df = data.export_baseline_inputs(res, tmp_path / "b.csv")
    row = engine.season_rows(res)[0]
    assert df.loc[0, "es"] == row[1] and df.loc[0, "ep"] == row[2]
    assert (tmp_path / "b.csv").exists()


def test_key_redaction():
    token = "apify_api_" + "Ab3" * 10
    hexkey = "0123456789abcdef" * 3
    out = fetch_prices.redact(f"error {token} and {hexkey}")
    assert token not in out and hexkey not in out


def test_fetch_gap_and_name_helpers():
    run = {"id": "abc", "startedAt": "2026-12-01T16:00:05.123Z"}
    assert fetch_prices.snapshot_name(run) == "2026-12-01T1600Z_run-abc.json"
    t = [datetime(2026, 12, 1, tzinfo=timezone.utc), datetime(2026, 12, 3, tzinfo=timezone.utc)]
    assert len(fetch_prices.find_gaps(t)) == 1


def steps_fixture(changes):
    rows, t, price = [], datetime(2026, 12, 1, 16, tzinfo=timezone.utc), 100.0
    local = datetime(2026, 12, 25).date()
    for dlog, dt in [(0.0, 0.0)] + changes:
        t += timedelta(days=dt)
        price *= math.exp(dlog)
        rows.append({"event_id": 1, "local_date": local.isoformat(), "scraped_at": t.strftime("%Y-%m-%dT%H:%M:%SZ"),
                     "days_out": (local - t.date()).days, "median": price, "lowest": 1, "average": 1, "listings": 1})
    return pd.DataFrame(rows)


def test_estimator_variance_and_uneven_steps():
    ch = data.daily_changes(steps_fixture([(0.1, 1), (-0.1, 1), (0.2, 2)]))
    stats = data._bucket_stats(ch)
    assert stats["mean"] == pytest.approx(0.2 / 4)
    expected = ((0.1 - 0.05) ** 2 + (-0.1 - 0.05) ** 2 + (0.2 - 0.1) ** 2 / 2) / 3
    assert stats["var"] == pytest.approx(expected)


def test_snapshot_pass_rule():
    for daily, ok in ((math.log(0.99), True), (math.log(0.999), False)):
        p = fixture_prices(daily, math.log(0.9) if ok else math.log(0.999))
        r = data.snapshot_check(p, decline_input=0.35)
        assert r["passed"] is ok, r["implied_decline"]


def test_snapshot_check_on_lowest_price():
    p = fixture_prices(0.0, 0.0)
    p["lowest"] = p["median"] * p["days_out"].map(lambda d: math.exp(0.01 * d))
    p.loc[0, "lowest"] = float("nan")
    med = data.snapshot_check(p)
    lo = data.snapshot_check(p, col="lowest")
    assert med["implied_decline"] == pytest.approx(0)
    assert lo["early"]["mean"] == pytest.approx(-0.01)
    assert lo["implied_decline"] == pytest.approx(1 - math.exp(-0.30))
    assert lo["early"]["n"] == med["early"]["n"] - 1
    with pytest.raises(ValueError):
        data.market_with_snapshot(engine.Market(), lo)


def test_market_with_snapshot():
    m = engine.Market()
    few = {"enough_late": False, "sigma_early": 0.1, "sigma_late": 0.2}
    many = {"enough_late": True, "sigma_early": 0.1, "sigma_late": 0.2}
    assert data.market_with_snapshot(m, few) == m
    swapped = data.market_with_snapshot(m, many)
    assert (swapped.sigma_early, swapped.sigma_late) == (0.1, 0.2)


def test_latest_per_day_keeps_whole_row():
    p = pd.DataFrame({
        "event_id": [1, 1], "local_date": ["2026-12-20"] * 2,
        "scraped_at": ["2026-12-08T15:00:00Z", "2026-12-08T16:00:00Z"], "days_out": [12, 12],
        "median": [100.0, 110.0], "lowest": [50.0, None], "average": [1.0, 1.0], "listings": [10, 11],
    })
    row = data.latest_per_day(p, "2026-12-08").iloc[0]
    assert row["median"] == 110.0 and pd.isna(row["lowest"])


def test_fetch_logs_each_failed_run_once(tmp_path):
    log = tmp_path / "log.csv"
    fetch_prices.log_attempt([{"attempt_time": "t", "run_id": "r1", "status": "failed", "records": 0, "error": ""}], log)
    assert ("r1", "failed") in fetch_prices.logged(log)
    assert fetch_prices.logged(tmp_path / "missing.csv") == set()


def test_load_baseline_falls_back_to_latest_day(monkeypatch, tmp_path):
    monkeypatch.setattr(data, "BASELINE", tmp_path / "missing.csv")
    base, provisional = data.load_baseline()
    assert provisional is not None
    assert base["event_id"].is_unique


def test_export_and_freeze_keep_files_without_force(tmp_path, monkeypatch, capsys):
    out = tmp_path / "baseline_inputs.csv"
    out.write_text("kept")
    monkeypatch.setattr(data, "BASELINE_INPUTS", out)
    data.main(["export"])
    assert out.read_text() == "kept"
    assert "add --force" in capsys.readouterr().out
    base = tmp_path / f"baseline_{data.BASELINE_DATE}.csv"
    base.write_text("kept")
    monkeypatch.setattr(data, "BASELINE", base)
    monkeypatch.setattr(data, "build_prices", lambda: data.load_prices())
    with pytest.raises(SystemExit, match="add --force"):
        data.main(["freeze"])
    assert base.read_text() == "kept"
    data.main(["freeze", "--day", "2026-12-07"])
    assert base.read_text() == "kept"
    assert (tmp_path / "baseline_2026-12-07.csv").exists()
    assert "baseline_2026-12-07.csv" in capsys.readouterr().out


def test_command_line_build(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(data, "build_prices", lambda: data.load_prices())
    data.main(["build"])
    assert "rows from" in capsys.readouterr().out
