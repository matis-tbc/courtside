import argparse
import json
import math
from datetime import date, datetime, timedelta
from pathlib import Path
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd

import engine
import fetch_prices
import optimizer

ROOT = Path(__file__).resolve().parent
SNAP_DIR = ROOT / "data" / "snapshots"
PRICES = ROOT / "data" / "prices.csv"
GAMES = ROOT / "games.csv"
BASELINE_DATE = "2026-12-08"
BASELINE = ROOT / "data" / f"baseline_{BASELINE_DATE}.csv"
BASELINE_INPUTS = ROOT / "data" / "baseline_inputs.csv"
DENVER = ZoneInfo("America/Denver")
PRICE_COLS = ["event_id", "local_date", "scraped_at", "days_out", "median", "lowest", "average", "listings"]
GAP_HOURS = fetch_prices.GAP_HOURS
MIN_LATE_OBS = 50
EARLY_STEPS = engine.HORIZON - engine.LATE_DAYS
Z80 = 1.2815515655446004


def _utc(stamp):
    return datetime.fromisoformat(stamp.replace("Z", "+00:00")).replace(tzinfo=ZoneInfo("UTC"))


def denver_date(stamp):
    return _utc(stamp).astimezone(DENVER).date()


def price_rows(records):
    rows = []
    for r in records:
        if r.get("medianPrice") is None or not r.get("startDateTimeLocal") or not r.get("scrapedAt"):
            continue
        scraped = _utc(r["scrapedAt"])
        # listings after tip-off are not a pre-game price
        if r.get("startDateTimeUtc") and scraped >= _utc(r["startDateTimeUtc"]):
            continue
        local = date.fromisoformat(r["startDateTimeLocal"][:10])
        rows.append({
            "event_id": int(r["eventId"]),
            "local_date": local.isoformat(),
            "scraped_at": scraped.strftime("%Y-%m-%dT%H:%M:%SZ"),
            "days_out": (local - scraped.astimezone(DENVER).date()).days,
            "median": float(r["medianPrice"]),
            "lowest": r.get("lowestPrice"),
            "average": r.get("averagePrice"),
            "listings": r.get("listingCount"),
        })
    return rows


def build_prices(snap_dir=SNAP_DIR, out=PRICES):
    rows, seen = [], set()
    for path in sorted(Path(snap_dir).glob("*_run-*.json")):
        run_id = path.stem.split("_run-", 1)[1]
        for row in price_rows(json.loads(path.read_text())):
            key = (run_id, row["event_id"])
            if key in seen:
                continue
            seen.add(key)
            rows.append(row)
    df = pd.DataFrame(rows, columns=PRICE_COLS).sort_values(["event_id", "scraped_at"]).reset_index(drop=True)
    if out is not None and df.empty:
        # raw downloads are not shipped; never overwrite the table with nothing
        raise SystemExit(f"no snapshots in {snap_dir}; {Path(out).name} left as it is")
    if out is not None:
        df.to_csv(out, index=False)
    return df


def load_games(path=GAMES):
    df = pd.read_csv(path, dtype={"star_name": str}, keep_default_na=False)
    df["event_id"] = df["event_id"].astype(int)
    return df


def load_prices(path=PRICES):
    return pd.read_csv(path)


def latest_per_day(prices, day):
    df = prices.copy()
    df["scrape_day"] = df["scraped_at"].map(lambda s: denver_date(s).isoformat())
    df = df[df["scrape_day"] == day].sort_values("scraped_at")
    return df.drop_duplicates("event_id", keep="last").drop(columns="scrape_day").reset_index(drop=True)


def freeze_baseline(prices, day=BASELINE_DATE, out=BASELINE):
    base = latest_per_day(prices, day)
    if base.empty:
        raise ValueError(f"no prices scraped on {day}")
    if out is not None:
        base[PRICE_COLS].to_csv(out, index=False)
    return base[PRICE_COLS]


def build_games(games, baseline, baseline_date=BASELINE_DATE, p_star=None):
    p_star = p_star or {}
    merged = games.merge(baseline[["event_id", "median"]], on="event_id", how="left")
    missing = merged[merged["median"].isna()]["event_id"].tolist()
    if missing:
        raise KeyError(f"no baseline price for event_id {missing}")
    start = date.fromisoformat(baseline_date)
    out = []
    for r in merged.itertuples():
        d0 = (date.fromisoformat(r.local_date) - start).days
        if d0 <= 0 or d0 > engine.HORIZON:
            continue
        out.append(engine.Game(
            event_id=int(r.event_id),
            d0=d0,
            p0=float(r.median),
            star_g=int(r.star_g),
            promo_g=int(r.promo_g),
            p_star=float(p_star.get(int(r.event_id), r.p_star_default)),
            opponent=r.opponent,
            star_name=r.star_name,
            local_date=r.local_date,
        ))
    return out


def find_gaps(prices, hours=GAP_HOURS):
    return fetch_prices.find_gaps([_utc(s) for s in prices["scraped_at"].unique()], hours)


def daily_changes(prices, col="median"):
    rows = []
    for _, g in prices.sort_values("scraped_at").groupby("event_id"):
        g = g.reset_index(drop=True)
        for a, b in zip(g.itertuples(), g.iloc[1:].itertuples()):
            dt = (_utc(b.scraped_at) - _utc(a.scraped_at)).total_seconds() / 86400
            pa, pb = getattr(a, col), getattr(b, col)
            if dt < 0.5 or not pa > 0 or not pb > 0:
                continue
            d = int(a.days_out)
            if d > engine.HORIZON or d < 1:
                continue
            rows.append({
                "event_id": a.event_id,
                "days_out": d,
                "bucket": "3 to 1" if d <= engine.LATE_DAYS else "30 to 4",
                "dlog": math.log(pb / pa),
                "dt": dt,
            })
    return pd.DataFrame(rows, columns=["event_id", "days_out", "bucket", "dlog", "dt"])


def _bucket_stats(ch):
    if ch.empty:
        return {"n": 0, "mean": float("nan"), "var": float("nan"), "zero_share": float("nan")}
    # pooled drift and variance per day for steps of uneven length
    m = ch["dlog"].sum() / ch["dt"].sum()
    v = float(np.mean((ch["dlog"] - m * ch["dt"]) ** 2 / ch["dt"]))
    return {"n": len(ch), "mean": float(m), "var": v, "zero_share": float(np.mean(ch["dlog"] == 0))}


def snapshot_check(prices, decline_input=engine.DECLINE, col="median"):
    ch = daily_changes(prices, col)
    early = _bucket_stats(ch[ch["bucket"] == "30 to 4"])
    late = _bucket_stats(ch[ch["bucket"] == "3 to 1"])
    implied = float("nan")
    if early["n"] and late["n"]:
        implied = 1 - math.exp(
            EARLY_STEPS * early["mean"] + engine.LATE_DAYS * late["mean"]
            + 0.5 * (EARLY_STEPS * early["var"] + engine.LATE_DAYS * late["var"])
        )
    passed = None if math.isnan(implied) else bool(0.2 <= implied <= 0.5 or abs(implied - decline_input) <= 0.10)
    listings = prices[prices["days_out"].between(0, engine.HORIZON)].groupby("days_out")["listings"].mean()
    return {
        "early": early,
        "late": late,
        "implied_decline": implied,
        "passed": passed,
        "enough_late": late["n"] >= MIN_LATE_OBS,
        "sigma_early": math.sqrt(early["var"]) if early["n"] else None,
        "sigma_late": math.sqrt(late["var"]) if late["n"] >= MIN_LATE_OBS else None,
        "listings_by_days_out": listings,
        "gaps": find_gaps(prices),
        "col": col,
    }


def market_with_snapshot(market, check):
    if check.get("col", "median") != "median":
        raise ValueError("the model's volatility comes from the median price only")
    if not check["enough_late"]:
        return market
    return engine.with_market(market, sigma_early=check["sigma_early"], sigma_late=check["sigma_late"])


def backtest(prices, market=engine.Market(), start=None, end=BASELINE_DATE):
    start = start or (date.fromisoformat(end) - timedelta(days=7)).isoformat()
    a = latest_per_day(prices, start)
    b = latest_per_day(prices, end)
    both = a.merge(b, on="event_id", suffixes=("_a", "_b"))
    mu, sigma = engine.step_params(market)
    rows = []
    for r in both.itertuples():
        d_a, d_b = int(r.days_out_a), int(r.days_out_b)
        if d_a > engine.HORIZON or d_b < 1 or d_b >= d_a:
            continue
        m = float(np.sum(mu[d_b + 1:d_a + 1]))
        s = math.sqrt(float(np.sum(sigma[d_b + 1:d_a + 1] ** 2)))
        center = math.log(r.median_a) + m
        actual = math.log(r.median_b)
        rows.append({
            "event_id": r.event_id,
            "days_out_start": d_a,
            "days_out_end": d_b,
            "median_start": r.median_a,
            "median_end": r.median_b,
            "low80": math.exp(center - Z80 * s),
            "high80": math.exp(center + Z80 * s),
            "inside": abs(actual - center) <= Z80 * s,
            "log_error": actual - center,
        })
    df = pd.DataFrame(rows)
    if df.empty:
        return {"n": 0, "coverage": None, "mean_log_error": None, "passed": None, "rows": df}
    coverage = float(df["inside"].mean())
    mle = float(df["log_error"].mean())
    return {
        "n": len(df),
        "coverage": coverage,
        "mean_log_error": mle,
        "passed": bool(0.70 <= coverage <= 0.90 and abs(mle) <= 0.05),
        "rows": df,
    }


def export_baseline_inputs(results, out=BASELINE_INPUTS):
    rows = []
    for r in results:
        g, rec = r["game"], r["rec"]
        rows.append({
            "event_id": g.event_id,
            "local_date": g.local_date,
            "opponent": g.opponent,
            "d0": g.d0,
            "p0": g.p0,
            "plan": rec["name"] if rec else "skip",
            "es": round(rec["es"], 2) if rec else 0.0,
            "ep": round(rec["ep"], 2) if rec else 0.0,
            "skip": int(rec is None),
        })
    df = pd.DataFrame(rows)
    if out is not None:
        df.to_csv(out, index=False)
    return df


def load_baseline(prices=None):
    if BASELINE.exists():
        return pd.read_csv(BASELINE), None
    prices = load_prices() if prices is None else prices
    latest = max(denver_date(s) for s in prices["scraped_at"]).isoformat()
    return latest_per_day(prices, latest), latest


def _fan_args(parser):
    parser.add_argument("--x", type=float, default=200.0)
    parser.add_argument("--loyalty", type=float, default=0.5)
    parser.add_argument("--care-star", type=float, default=0.5)
    parser.add_argument("--care-promo", type=float, default=0.5)
    parser.add_argument("--travel", type=float, default=20.0)
    parser.add_argument("--floor", type=float, default=70)
    parser.add_argument("--p-star", action="append", default=[], help="event_id=chance, repeatable")


def _setup(args):
    prices = load_prices()
    baseline, provisional = load_baseline(prices)
    if provisional:
        print(f"provisional: prices from {provisional}, the frozen baseline is not in yet")
    p_star = {int(k): float(v) for k, v in (s.split("=") for s in args.p_star)}
    games = build_games(load_games(), baseline, p_star=p_star)
    market = market_with_snapshot(engine.Market(), snapshot_check(prices))
    fan = engine.Fan(x=args.x, loyalty=args.loyalty, care_star=args.care_star,
                     care_promo=args.care_promo, travel=args.travel)
    return games, market, fan


def main(argv=None):
    parser = argparse.ArgumentParser(prog="data.py")
    sub = parser.add_subparsers(dest="cmd", required=True)
    sub.add_parser("build", help="rebuild data/prices.csv from every snapshot")
    fr = sub.add_parser("freeze", help="freeze one day's prices as the baseline")
    fr.add_argument("--day", default=BASELINE_DATE)
    fr.add_argument("--force", action="store_true", help="overwrite an existing baseline file")
    ex = sub.add_parser("export", help="write data/baseline_inputs.csv for the excel check")
    _fan_args(ex)
    ex.add_argument("--budget", type=float, default=600)
    ex.add_argument("--max-games", type=int, default=4)
    ex.add_argument("--force", action="store_true", help="overwrite data/baseline_inputs.csv, the file the excel check was solved from")
    dm = sub.add_parser("demo", help="find fan settings where a lower star chance flips wait to skip")
    _fan_args(dm)
    dm.add_argument("--event", type=int, default=0, help="0 scans every game with a star")
    dm.add_argument("--budget", type=float, default=600)
    dm.add_argument("--max-games", type=int, default=4)
    args = parser.parse_args(argv)

    if args.cmd == "build":
        df = build_prices()
        sc = snapshot_check(df)
        print(f"{len(df)} rows from {df['scraped_at'].str[:13].nunique()} pulls")
        print(f"daily steps: {sc['early']['n']} early, {sc['late']['n']} late; gaps over {GAP_HOURS} h: {len(sc['gaps'])}")
    elif args.cmd == "freeze":
        out = BASELINE.with_name(f"baseline_{args.day}.csv")
        if out.exists() and not args.force:
            raise SystemExit(f"{out.name} already exists and the app prices from it; add --force to overwrite it")
        base = freeze_baseline(build_prices(), args.day, out=out)
        print(f"froze {len(base)} games from {args.day} into {out.name}")
    elif args.cmd == "export":
        games, market, fan = _setup(args)
        results = engine.evaluate_all(games, fan, market, args.floor)
        out = BASELINE_INPUTS if args.force or not BASELINE_INPUTS.exists() else None
        df = export_baseline_inputs(results, out=out)
        rows = engine.season_rows(results)
        plan = optimizer.plan_season(rows, args.budget, args.max_games)
        print(df.to_string(index=False))
        print(f"season plan: {plan}; budget shadow price {optimizer.budget_dual(rows, args.budget, args.max_games):.4f} per $1")
        print(f"sigma used: {market.sigma_early:.4f} early, {market.sigma_late:.4f} late")
        if out is None:
            print(f"{BASELINE_INPUTS.name} not written: the excel check was solved from it; add --force to overwrite it")
    elif args.cmd == "demo":
        games, market, _ = _setup(args)
        events = [args.event] if args.event else [g.event_id for g in games if g.star_g]
        for event in events:
            _demo_search(args, games, market, event)


def _demo_search(args, games, market, event):
    idx = next(i for i, g in enumerate(games) if g.event_id == event)
    found = 0
    for x in range(150, 401, 10):
        for loyalty in (0.2, 0.35, 0.5, 0.65, 0.8):
            for care_star in (0.5, 0.75, 1.0):
                fan = engine.Fan(x=float(x), loyalty=loyalty, care_star=care_star,
                                 care_promo=args.care_promo, travel=args.travel)
                out = {}
                for chance in (0.9, 0.5):
                    trial = list(games)
                    trial[idx] = engine.with_game(games[idx], p_star=chance)
                    res = engine.evaluate_all(trial, fan, market, args.floor)
                    rows = engine.season_rows(res)
                    out[chance] = (res[idx], optimizer.plan_season(rows, args.budget, args.max_games),
                                   optimizer.budget_dual(rows, args.budget, args.max_games))
                (hi, plan_hi, dual), (lo, plan_lo, _) = out[0.9], out[0.5]
                if engine.verdict_kind(hi["verdict"]) != "WAIT" or lo["verdict"] != "SKIP" or hi["borderline"]:
                    continue
                if event not in plan_hi["picks"]:
                    continue
                conv = engine.convergence(hi["game"], fan, market, args.floor)
                print(f"{games[idx].opponent}: x {x} loyalty {loyalty} care_star {care_star}: "
                      f"{hi['verdict']} -> SKIP; plan {plan_hi['objective']} -> {plan_lo['objective']}; "
                      f"shadow price {dual:.3f}; convergence {'pass' if conv['passed'] else 'fail'}")
                found += 1
    print(f"{found} settings flip {games[idx].opponent} and change the season plan")


if __name__ == "__main__":
    main()
