import subprocess
import sys
from datetime import date, timedelta

import altair as alt
import numpy as np
import pandas as pd
import streamlit as st

import analysis
import data
import engine
import optimizer

st.set_page_config(page_title="courtside", layout="wide")


@st.cache_data
def load_inputs():
    prices = data.load_prices()
    baseline, provisional = data.load_baseline(prices)
    return data.load_games(), prices, baseline, provisional


@st.cache_data
def snapshot_for(prices, decline, col="median"):
    return data.snapshot_check(prices, decline, col)


@st.cache_data
def draws_for(event_id, d0, n=engine.N_DRAWS):
    return engine.simulate_game(event_id, d0, n)


def evaluate(games, fan, market, floor):
    return [engine.evaluate_game(g, fan, market, floor, draws_for(g.event_id, g.d0)) for g in games]


def money(v):
    return "-" if v is None else f"-${-v:,.2f}" if v < 0 else f"${v:,.2f}"


def game_label(g):
    return f"{fmt_day(game_day(g))}  {g.opponent}"


def action(r):
    rec, g = r["rec"], r["game"]
    if rec is None:
        return "skip"
    if rec["kind"] == "today":
        return f"buy now ({BUY_DAY})"
    if rec["kind"] == "day":
        return f"buy on {buy_date(g, rec['arg'])}"
    return f"price alert at {dollars(rec['arg'] * g.p0)}, buy by {buy_date(g, 1)} at the latest"


def conf_cell(p, floor):
    pct, under = analysis.floor_pct(p["conf"], floor)
    if p["eligible"]:
        return pct
    return f"{pct} (below your {floor:.0f}% floor)" if under else f"{pct} (loses money)"


def dollars(v):
    return f"${v:,.0f}"


def fmt_day(d):
    return f"{d:%b} {d.day}"


def game_day(g):
    return date.fromisoformat(g.local_date)


def buy_date(g, k):
    # k days out, counted back from the game date
    return fmt_day(game_day(g) - timedelta(days=k))


BUY_DAY = fmt_day(date.fromisoformat(data.BASELINE_DATE))
# excel solver on data/baseline_inputs.csv (courtside-excel.xlsx, dec 8)
EXCEL_SOLVER = {600: (286.47, ("Atlanta Hawks", "Indiana Pacers", "Detroit Pistons", "Phoenix Suns")),
                300: (202.91, ("Detroit Pistons", "Phoenix Suns"))}


def plan_name(p, g):
    if p["kind"] == "today":
        return f"buy today ({BUY_DAY})"
    if p["kind"] == "day":
        return f"buy on {buy_date(g, p['arg'])}"
    return f"price alert at {dollars(p['arg'] * g.p0)}"


def seat_price(p):
    # price if you get a seat; expected price paid counts $0 for a sellout
    return p["ep"] / (1 - p["miss"]) if p["miss"] < 1 else None


def why(r, floor, decline):
    rec, g, plans = r["rec"], r["game"], r["plans"]
    today = plans[0]
    waits = [p for p in plans[1:] if p["eligible"]]
    if rec is None:
        best = max(plans, key=lambda p: p["es"])
        worth = float(r["value"].mean())
        gap = "is less than" if worth < g.p0 else "is above"
        return (f"why: what this game is worth to you (about {dollars(worth)}) {gap} today's price of {dollars(g.p0)}. "
                f"the best option, {plan_name(best, g)}, leaves {money(best['es'])} and works out {analysis.floor_pct(best['conf'], floor)[0]} "
                f"of the time; nothing both works out at least {floor}% of the time and leaves value over.")
    if rec["kind"] == "today":
        if not waits:
            return (f"why: no waiting plan both works out at least {floor}% of the time and leaves value over, "
                    "so buy while seats are sure.")
        best = max(waits, key=lambda p: p["es"])
        return (f"why: waiting doesn't pay enough here. the best waiting plan, {plan_name(best, g)}, leaves {money(best['es'])} vs "
                f"{money(today['es'])} for buying today: not a clear enough gain (more than 2 standard errors) "
                "to risk seats running out.")
    cost = seat_price(rec)
    text = (f"why: the model expects prices to fall about {decline}% over the month, most of it in the last 3 days. "
            f"if you get a seat, waiting costs about {dollars(cost)} instead of {dollars(g.p0)} today. "
            f"the risk is that seats run out first ({rec['miss']:.0%} of simulated futures). counting that risk, "
            f"waiting leaves {money(abs(r['w']))} {'more' if r['w'] >= 0 else 'less'} value over (expected surplus) "
            f"than buying today and works out "
            f"{rec['conf']:.0%} of the time")
    if today["es"] <= 0:
        text += f"; buying today would cost more than the game is worth to you"
    elif not r["today_eligible"]:
        text += f"; buying today works out only {analysis.floor_pct(today['conf'], floor)[0]} of the time"
    return text + "."


def short_verdict(r):
    rec = r["rec"]
    if rec is None or rec["kind"] == "today":
        return r["verdict"]
    return f"WAIT: {plan_name(rec, r['game'])}"


OVER_WARN = 0.20  # show the budget warning at this chance of going over

SURPLUS_HELP = ("what the games are worth to you minus what you pay, averaged over the simulated price paths; "
                "$0 for a game you miss because seats ran out")
DUAL_HELP = ("how much more value an extra $1 of budget would add; $0 means the budget isn't what's holding you back "
             "(from the lp relaxation)")

PROVES = {
    "1": "the python optimizer and excel solver pick the same games",
    "2": "the price simulation is coded right",
    "3": "the simulated price drop is the one we put in",
    "4": "our assumed price moves look like real seatgeek price moves",
    "4b": "how far the cheapest seat a buyer can get really falls, as backing for the assumed drop",
    "5": "each piece of the code gives known answers",
    "6": "the simulated plans match exact formulas, so the plan math is right",
    "7": "how the recommendation compares with simple rules for this game",
    "8": "simulation noise isn't driving the verdict",
    "9": "the integer program finds the true best set of games",
    "10": "the predicted price range catches real later prices",
    "11": "the plan stays within the budget and game limit and never picks a skip game",
}

VERDICT_COLORS = {"BUY NOW": "#2e9e5b", "WAIT": "#d49a1f", "SKIP": "#c0504d"}


def color_verdict(v):
    return f"color: {VERDICT_COLORS.get(str(v).split(':')[0], 'inherit')}; font-weight: 600"


def color_action(v):
    return color_verdict("BUY NOW" if v.startswith("buy now") else "SKIP" if v == "skip" else "WAIT")


def color_result(v):
    # the result can carry a warning after the word
    return {"pass": "color: #2e9e5b; font-weight: 600", "fail": "color: #c0504d; font-weight: 600"}.get(str(v).split(" ")[0], "")


def table_height(df):
    return 38 + 35 * len(df)


games_df, prices, baseline, provisional = load_inputs()

if "p_star" not in st.session_state:
    st.session_state.p_star = {int(r.event_id): float(r.p_star_default) for r in games_df.itertuples()}

with st.sidebar:
    st.header("about you")
    st.caption("start here: set the first question; the rest can stay as they are")
    x = st.slider("what would you pay for a regular nuggets game? ($)", 50, 500, 200, 5,
                  help="the most you'd happily pay for an ordinary home game, before stars or promos (X in the model)")
    loyalty = st.slider("how big a nuggets fan are you?", 0.0, 1.0, 0.5, 0.05,
                        help="0 casual, 0.5 typical, 1 die-hard; higher raises the value of every game (loyalty)")
    care_star = st.slider("do star players make a game worth more to you?", 0.0, 1.0, 0.5, 0.05,
                          help="0 not at all, 1 a lot: how much more a game is worth when the other team brings a star who plays")
    care_promo = st.slider("do giveaways and theme nights matter?", 0.0, 1.0, 0.5, 0.05,
                           help="0 not at all, 1 a lot: how much a giveaway or theme night adds (promo nights)")
    with st.expander("travel"):
        travel = st.number_input("travel and parking per game ($)", 0.0, 200.0, 20.0, 5.0)
    st.header("your limits")
    budget = st.number_input("budget ($)", 0, 5000, 600, 50)
    max_games = st.number_input("max games", 1, 7, 4, 1)
    floor = st.slider("how sure do you need to be? (%)", 0, 100, 70, 1,
                      help="the app only recommends a way of buying that works out at least this often: "
                           "you get a seat and the game is worth more than you paid (confidence floor)")
    with st.expander("market assumptions"):
        decline = st.slider("mean price decline, 30 days to game day (%)", 0, 60, 35, 1)
        late_risk = st.slider("late run-out risk, last 2 days (%)", 0, 40, 15, 1)
        daily_risk = st.slider("daily run-out risk (%)", 0.0, 2.0, 0.5, 0.1)

fan = engine.Fan(x=float(x), loyalty=loyalty, care_star=care_star, care_promo=care_promo, travel=float(travel))
sc = snapshot_for(prices, decline / 100)
market = data.market_with_snapshot(
    engine.Market(decline=decline / 100, late_risk=late_risk / 100, daily_risk=daily_risk / 100), sc)
with st.sidebar:
    if sc["enough_late"]:
        st.caption(f"daily price swings from the collected data: {market.sigma_early:.3f} early, {market.sigma_late:.3f} in the last 3 days")
    else:
        st.caption(f"daily price swings assumed: {market.sigma_early:.2f} early, {market.sigma_late:.2f} in the last 3 days")
games = data.build_games(games_df, baseline, p_star=st.session_state.p_star)
results = evaluate(games, fan, market, floor)
rows = engine.season_rows(results)
season = optimizer.plan_season(rows, budget, int(max_games))

st.title("courtside")
st.caption("buy nuggets tickets now, or wait?")
with st.expander("how it works"):
    st.markdown(
        "1. set what a regular game is worth to you and what you care about in the sidebar.\n"
        "2. for each home game the model starts from today's real seatgeek price and simulates "
        f"{engine.N_DRAWS:,} ways the price could move until game day, including the chance tickets run out.\n"
        "3. it compares buying today with waiting and keeps the best plan you can be confident in "
        "(confidence = share of simulated futures where you get a seat and the game is worth more than you paid).\n"
        "4. an integer program picks which games to go to within your budget and game limit.")
if provisional:
    st.info(f"provisional: {provisional} prices, modeled as if you were buying on {data.BASELINE_DATE} "
            "(days out count from that date); the frozen baseline replaces them on that day")
else:
    st.caption(f"\"today\" in this app means {BUY_DAY}, 2026, the last price pull")

tab1, tab2, tab_cmp, tab3 = st.tabs(["your plan", "one game up close", "compare and what-ifs", "how we checked it"])

with tab1:
    picked = [r for r in results if r["game"].event_id in season["picks"]]
    over = optimizer.overspend_prob([r["rec"]["paid"] for r in picked], budget)
    if picked:
        st.subheader(f"your plan: {len(picked)} of {len(games)} games, "
                     f"about {dollars(season['spend'])} of your ${budget:,} budget")
        plan_df = pd.DataFrame([{
            "date": fmt_day(game_day(r["game"])),
            "game": r["game"].opponent,
            "what to do": action(r),
            "likely price if you get a seat": dollars(seat_price(r["rec"])),
            "today's price": dollars(r["game"].p0),
            "chance seats run out first": f"{r['rec']['miss']:.0%}",
        } for r in picked])
        st.dataframe(plan_df.style.map(color_action, subset=["what to do"]),
                     hide_index=True, width="stretch", height=table_height(plan_df))
    else:
        st.subheader("your plan: no games")
    skipped = [r["game"].opponent for r in results if r["rec"] is None]
    left_out = [r["game"].opponent for r in results if r["rec"] is not None and r["game"].event_id not in season["picks"]]
    if skipped:
        st.write(f"**skipping:** {', '.join(skipped)}. at today's prices no way of buying is both likely enough "
                 "to work out and worth what it would cost you.")
    if left_out:
        st.write(f"**left out to stay within your budget and game limit:** {', '.join(left_out)}.")
    if picked:
        st.write(f"across these {len(picked)} games you keep about {dollars(season['objective'])} of value beyond what you pay "
                 f"(expected surplus). there's a {over:.0%} chance the real total goes over budget.")
        if over >= OVER_WARN:
            st.warning(f"budget warning: a {over:.0%} chance of going over. the plan keeps your budget only on average, "
                       "because waiting means you don't know the exact price. if you can't go over, set a lower budget.")

    with st.expander(f"all {len(games)} games"):
        c1, c2, c3 = st.columns(3)
        c1.metric("value left over (expected surplus)", money(season["objective"]), help=SURPLUS_HELP)
        c2.metric("games in the plan", f"{len(picked)} of {len(games)}")
        c3.metric("likely total spend (expected spend)", money(season["spend"]), help=f"of your ${budget:,} budget")
        table = pd.DataFrame([{
            "game": game_label(r["game"]),
            "verdict": short_verdict(r),
            "today's price": money(r["game"].p0),
            "average price paid, sellouts count $0 (expected price paid)": money(r["rec"]["ep"]) if r["rec"] else "-",
            "value left over (expected surplus)": money(r["rec"]["es"]) if r["rec"] else "-",
            "in plan": "yes" if r["game"].event_id in season["picks"] else "",
        } for r in results])
        st.dataframe(table.style.map(color_verdict, subset=["verdict"]), hide_index=True, width="stretch",
                     height=table_height(table))
with tab2:
    pick = st.selectbox("game", range(len(games)), format_func=lambda i: game_label(games[i]))
    g = games[pick]
    if g.star_g:
        key = f"star_{g.event_id}"
        if key not in st.session_state:
            st.session_state[key] = st.session_state.p_star[g.event_id]
        chance = st.slider(f"chance {g.star_name} plays", 0.0, 1.0, step=0.05, key=key)
        if chance != st.session_state.p_star[g.event_id]:
            st.session_state.p_star[g.event_id] = chance
            st.rerun()
    r = results[pick]
    rec = r["rec"]
    note = " (borderline: the chance it works out is within 2 standard errors of your setting)" if r["borderline"] else ""
    if r["verdict"] == "SKIP":
        st.error(f"SKIP: no way of buying works out at least {floor}% of the time and leaves value over{note}")
    elif r["verdict"] == "BUY NOW":
        st.success(f"BUY NOW ({BUY_DAY}) at {money(g.p0)}{note}")
    else:
        st.warning(f"WAIT: {action(r)}{note}")
    st.write(why(r, floor, decline))

    days = np.arange(g.d0, 0, -1)
    when = [game_day(g) - timedelta(days=int(k)) for k in days]
    band = pd.DataFrame({
        "date": pd.to_datetime(when),
        "low": np.percentile(r["paths"][:, days], 10, axis=0),
        "high": np.percentile(r["paths"][:, days], 90, axis=0),
        "series": "80% of simulated prices",
    })
    lines = pd.concat([
        pd.DataFrame({"date": pd.to_datetime(when), "price": np.percentile(r["paths"][:, days], 50, axis=0),
                      "series": "middle simulated price"}),
        pd.DataFrame({"date": pd.to_datetime(when), "price": float(r["value"].mean()),
                      "series": "what it's worth to you"}),
    ])
    names = ["80% of simulated prices", "middle simulated price", "what it's worth to you"]
    color = alt.Color("series:N", title=None, legend=alt.Legend(orient="bottom"),
                      scale=alt.Scale(domain=names, range=["#9ecae9", "#1f77b4", "orange"]))
    xenc = alt.X("date:T", title=None, axis=alt.Axis(format="%b %d", tickCount="day"))
    layers = [
        alt.Chart(band).mark_area(opacity=0.35).encode(
            x=xenc, y=alt.Y("low:Q", title="price ($)", scale=alt.Scale(zero=False)), y2="high:Q", color=color),
        alt.Chart(lines).mark_line().encode(
            x=xenc, y="price:Q", color=color,
            strokeDash=alt.StrokeDash("series:N", legend=None, scale=alt.Scale(domain=names, range=[[1, 0], [1, 0], [6, 4]]))),
    ]
    marks = [{"date": pd.Timestamp(when[0]), "price": g.p0, "label": f"today {dollars(g.p0)}"}]
    if rec is not None and rec["kind"] == "day":
        k = rec["arg"]
        marks.append({"date": pd.Timestamp(game_day(g) - timedelta(days=k)),
                      "price": float(np.percentile(r["paths"][:, k], 50)), "label": f"buy on {buy_date(g, k)}"})
    if rec is not None and rec["kind"] == "threshold":
        alert = pd.DataFrame({"price": [rec["arg"] * g.p0], "label": [f"price alert {dollars(rec['arg'] * g.p0)}"]})
        layers.append(alt.Chart(alert).mark_rule(color="#2e9e5b", strokeDash=[2, 2]).encode(y="price:Q"))
        layers.append(alt.Chart(alert).mark_text(align="left", dx=4, dy=-7, color="#2e9e5b").encode(
            y="price:Q", text="label:N", x=alt.value(0)))
    mk = pd.DataFrame(marks)
    layers.append(alt.Chart(mk).mark_point(filled=True, size=70, color="#2e9e5b").encode(x=xenc, y="price:Q"))
    layers.append(alt.Chart(mk).mark_text(dy=-12, color="#2e9e5b").encode(x=xenc, y="price:Q", text="label:N"))
    st.altair_chart(alt.layer(*layers), width="stretch")

    plans = r["plans"]
    shown = [p for p in plans if p["kind"] != "threshold"]
    if r["threshold_row"]:
        shown.append(r["threshold_row"])
    plan_table = pd.DataFrame([{
        "way of buying": plan_name(p, g),
        "value left over (expected surplus)": money(p["es"]),
        "average price paid, sellouts count $0 (expected price paid)": money(p["ep"]),
        "chance it works out (confidence)": conf_cell(p, floor),
        "recommended": "yes" if rec is not None and p is rec else "",
    } for p in shown])
    st.dataframe(plan_table, hide_index=True, width="stretch", height=table_height(plan_table))
    with st.expander("details"):
        st.dataframe(pd.DataFrame([{
            "plan": p["name"],
            "expected surplus": round(p["es"], 2),
            "standard error": round(p["se_es"], 2),
            "expected price paid": round(p["ep"], 2),
            "confidence": round(p["conf"], 3),
            "miss rate": round(p["miss"], 3),
            "eligible": p["eligible"],
            "borderline": p["borderline"],
        } for p in plans]), hide_index=True, width="stretch")
        st.write(f"today's median price {money(g.p0)}, {g.d0} days out, {engine.N_DRAWS:,} simulated paths (seed {engine.seed_for(g.event_id)})")

with tab_cmp:
    st.subheader("your budget")
    dual = optimizer.budget_dual(rows, budget, int(max_games))
    st.metric("value of one more budget dollar (shadow price)", f"${dual:,.2f} per $1", help=DUAL_HELP)
    st.write(f"chance the real spend goes over budget: {over:.1%} (the budget holds on average; wait plans pay a random price)")
    with st.expander("budget range for this shadow price"):
        if st.toggle("find the budget range for this shadow price"):
            rng = optimizer.budget_range(rows, budget, int(max_games))
            low = f"${rng['low']:,.0f}" + (" or less" if rng["low_open"] else "")
            high = f"${rng['high']:,.0f}" + (" or more" if rng["high_open"] else "")
            st.write(f"${rng['dual']:,.2f} per $1 holds from about {low} to {high} (to the nearest $10)")
            st.line_chart(pd.DataFrame(rng["sweep"], columns=["budget", "shadow price"]).set_index("budget"))

    st.subheader("against simple strategies")
    cmp = analysis.compare_strategies(results, budget, int(max_games))
    ct, today, wait = cmp["courtside"], cmp["buy every game today"], cmp["always wait to 1 day out"]
    st.write(f"**takeaway:** {analysis.today_takeaway(ct, today)} " + analysis.wait_takeaway(ct, wait))
    st.dataframe(pd.DataFrame([{
        "strategy": label,
        "value left over (expected surplus)": money(s["objective"]),
        "likely total spend (expected spend)": money(s["spend"]),
        "games": s["games"],
        "games likely missed (sold out)": f"{s['missed']:.2f}",
        "lowest chance it works out (confidence)": "-" if s["min_conf"] is None else f"{s['min_conf']:.0%}",
        "chance over budget": f"{s['over']:.1%}",
    } for label, s in cmp.items()]), hide_index=True, width="stretch")
    st.caption("same games, budget and game limit for every strategy; the simple ones skip only games they expect to "
               "lose money on and ignore how sure you need to be")

    st.subheader("what-if scenarios")
    scen = pd.DataFrame(analysis.run_scenarios(
        games, analysis.scenario_list(fan, market, floor, budget, int(max_games), sc), draws_for))
    base = scen.iloc[0]["games picked"]
    changed = int((scen["games picked"] != base).sum())
    st.write(f"**takeaway:** in {changed} of {len(scen) - 1} what-ifs the games you'd go to change; compare each row's "
             "games and value left over with the first row to see which settings move the plan.")
    shown_scen = scen.assign(**{"chance over budget": scen["chance over budget"] * 100})
    st.dataframe(shown_scen, hide_index=True, width="stretch", height=table_height(scen), column_config={
        "expected surplus": st.column_config.NumberColumn("value left over (expected surplus)", format="$%.2f"),
        "expected spend": st.column_config.NumberColumn("likely total spend (expected spend)", format="$%.2f"),
        "budget shadow price": st.column_config.NumberColumn("value of one more budget dollar (shadow price)", format="$%.2f"),
        "chance over budget": st.column_config.NumberColumn(format="%.1f%%"),
    })
    st.caption("each row changes your current settings as its name says and re-runs the whole model")
    st.download_button("download scenarios (csv)", scen.to_csv(index=False), "courtside_scenarios.csv", "text/csv")

with tab3:
    demo = games[pick]
    demo_r = results[pick]
    checks = []
    if data.BASELINE_INPUTS.exists():
        try:
            xl_in = pd.read_csv(data.BASELINE_INPUTS)
            xl = [(int(r.event_id), float(r.es), float(r.ep), int(r.skip) == 1) for r in xl_in.itertuples()]
            name = dict(zip(xl_in["event_id"], xl_in["opponent"]))
            got = {b: optimizer.plan_season(xl, b, 4) for b in EXCEL_SOLVER}
            dual = optimizer.budget_dual(xl, 300, 4)
            ok = all(got[b]["objective"] == obj and {name[g] for g in got[b]["picks"]} == set(teams)
                     for b, (obj, teams) in EXCEL_SOLVER.items()) and round(dual, 2) == 0.37
            if ok:
                detail = (f"demo fan, {BUY_DAY}: $286.47 at $600 (Hawks, Pacers, Pistons, Suns), "
                          "$202.91 at $300 (Pistons, Suns), shadow price $0.37, same in excel and python")
            else:
                detail = (f"demo fan, {BUY_DAY} prices. excel solver: $286.47 at $600 (Hawks, Pacers, Pistons, Suns); "
                          f"$202.91 at $300 (Pistons, Suns), shadow price $0.37. python on the same inputs: "
                          f"{money(got[600]['objective'])}; {money(got[300]['objective'])}, ${dual:.2f}")
            checks.append(("1. season plan matches excel solver", "pass" if ok else "fail", detail))
        except Exception as err:
            checks.append(("1. season plan matches excel solver", "fail", f"could not re-solve data/baseline_inputs.csv: {err}"))
    else:
        checks.append(("1. season plan matches excel solver", "not run", "needs data/baseline_inputs.csv"))
    mp = engine.check_mean_price(demo, market)
    checks.append(("2. mean price matches the closed form", "pass" if all(m["passed"] for m in mp) else "fail",
                   "; ".join(f"day {m['day']}: {money(m['simulated'])} vs {money(m['closed_form'])}" for m in mp)))
    dc = engine.check_decline(market)
    status = "pass" if dc["passed"] else "fail"
    if not dc["in_published_range"]:
        status += " (warning: input outside the published 20 to 50%)"
    checks.append(("3. simulated 30-day decline equals the input", status,
                   f"{dc['simulated']:.1%} vs {dc['input']:.0%} (se {dc['se']:.2%})"))
    if sc["passed"] is None:
        checks.append(("4. snapshot check", "not run", "needs at least two daily pulls in both day buckets"))
    elif not sc["enough_late"]:
        checks.append(("4. snapshot check", "not enough data yet",
                       f"{sc['late']['n']} of {data.MIN_LATE_OBS} late daily steps so far; "
                       f"implied decline {sc['implied_decline']:.1%} from {sc['early']['n']} early steps"))
    else:
        checks.append(("4. snapshot check", "pass" if sc["passed"] else "fail",
                       f"daily changes in the median price imply a {abs(sc['implied_decline']):.1%} {'drop' if sc['implied_decline'] >= 0 else 'rise'} over 30 days "
                       f"vs our assumed {decline / 100:.0%} drop; {sc['early']['n']} early and {sc['late']['n']} late daily steps"))
    lo = None
    if "lowest" in prices and pd.api.types.is_numeric_dtype(prices["lowest"]):
        lo = snapshot_for(prices, decline / 100, "lowest")
    if lo and lo["passed"] is not None and lo["enough_late"]:
        checks.append(("4b. snapshot check on the cheapest seat", "shown",
                       f"cheapest seat {'falls' if lo['implied_decline'] >= 0 else 'rises'} {abs(lo['implied_decline']):.1%} "
                       f"over 30 days vs our assumed {decline / 100:.0%} drop; "
                       "the model itself prices from the median (check 4)"))
    checks.append(("5. unit tests", "run below", "uv run pytest"))
    cf = engine.closed_form_summary([row for res in results for row in engine.check_closed_form(res, fan, market)])
    checks.append(("6. closed form vs simulation, fixed-day plans", "pass" if cf["passed"] else "fail",
                   f"{cf['within']} of {cf['total']} comparisons within 2 standard errors (about 95% expected by chance), "
                   f"largest gap {cf['worst_z']:.2f} standard errors"))
    bm = engine.benchmarks(demo_r)
    checks.append(("7. benchmarks for " + demo.opponent, "shown", analysis.benchmark_line(bm, floor)))
    cv = engine.convergence(demo, fan, market, floor)
    checks.append(("8. convergence for " + demo.opponent, "pass" if cv["passed"] else "fail",
                   analysis.convergence_line(cv["rows"])))
    bf = optimizer.brute_force(rows, budget, int(max_games))
    checks.append(("9. brute force over every subset", "pass" if abs(bf["objective"] - season["objective"]) < 0.005 else "fail",
                   f"{money(bf['objective'])} vs {money(season['objective'])}"))
    bt = data.backtest(prices, market)
    if bt["n"] == 0:
        checks.append(("10. backtest", "not run", "needs prices a week apart"))
    else:
        checks.append(("10. backtest", "pass" if bt["passed"] else "fail",
                       f"{bt['n']} games, 80% band coverage {bt['coverage']:.1%}, mean log error {bt['mean_log_error']:+.3f}"))
    cc = optimizer.check_constraints(rows, season, budget, int(max_games))
    checks.append(("11. season plan obeys the constraints", "pass" if cc["passed"] else "fail",
                   "; ".join(f"{k}: {'yes' if v else 'no'}" for k, v in cc["tests"].items())))
    check_df = pd.DataFrame(checks, columns=["check", "result", "detail"])
    check_df.insert(1, "what this proves", [PROVES.get(c.split(".")[0], "") for c in check_df["check"]])
    st.dataframe(check_df.style.map(color_result, subset=["result"]), hide_index=True, width="stretch",
                 height=table_height(check_df), column_config={
                     "check": st.column_config.TextColumn(width=285),
                     "what this proves": st.column_config.TextColumn(width=525),
                     "result": st.column_config.TextColumn(width=80),
                     "detail": st.column_config.TextColumn(width=870),
                 })
    st.caption(f"checks 7 and 8 use the game picked on the one game up close tab: {game_label(demo)}")
    why_fail = {}
    if sc["passed"] is False:
        why_fail["4"] = analysis.snapshot_reason(sc, data.EARLY_STEPS)
    if bt["n"] and not bt["passed"]:
        why_fail["10"] = analysis.backtest_reason(bt)
    failed = [c.split(".")[0] for c, r, _ in checks if r == "fail" and c.split(".")[0] in why_fail]
    if failed:
        st.caption("; ".join(f"check {n} fails: {why_fail[n]}" for n in failed)
                   + ". pass rules unchanged since Dec 2")

    with st.expander("snapshot check details"):
        st.write(f"share of daily steps with no price change: early {sc['early']['zero_share']:.0%}, late {sc['late']['zero_share']:.0%}"
                 if sc["early"]["n"] and sc["late"]["n"] else "not enough daily steps yet")
        gaps = ", ".join(f"{a:%b %d %H:%M} to {b:%b %d %H:%M} utc" for a, b in sc["gaps"]) or "none"
        st.write(f"gaps over {data.GAP_HOURS} hours between pulls: {gaps}")
        if len(sc["listings_by_days_out"]):
            st.caption("average listings by days out (evidence for the run-out risk)")
            st.bar_chart(sc["listings_by_days_out"].rename("listings"))

    st.subheader("sensitivity for " + demo.opponent)
    sens = []
    for label, m in [
        ("premiums half", engine.with_market(market, a_l=engine.A_L / 2, c_star=engine.C_STAR / 2, c_promo=engine.C_PROMO / 2)),
        ("premiums double", engine.with_market(market, a_l=engine.A_L * 2, c_star=engine.C_STAR * 2, c_promo=engine.C_PROMO * 2)),
        ("late risk 5%", engine.with_market(market, late_risk=0.05)),
        ("late risk 15%", engine.with_market(market, late_risk=0.15)),
        ("late risk 30%", engine.with_market(market, late_risk=0.30)),
        ("daily risk 0%", engine.with_market(market, daily_risk=0.0)),
        ("daily risk 0.5%", engine.with_market(market, daily_risk=0.005)),
        ("daily risk 1%", engine.with_market(market, daily_risk=0.01)),
    ]:
        s = engine.evaluate_game(demo, fan, m, floor, draws_for(demo.event_id, demo.d0))
        sens.append({"setting": label, "verdict": short_verdict(s), "value left over (expected surplus)": money(s["rec"]["es"]) if s["rec"] else "-"})
    st.dataframe(pd.DataFrame(sens), hide_index=True, width="stretch")

    if st.button("run unit tests"):
        with st.spinner("running the unit tests, about 10 seconds"):
            out = subprocess.run([sys.executable, "-m", "pytest", "-q"], capture_output=True, text=True, cwd=data.ROOT)
        if "No module named pytest" in out.stderr:
            st.info("pytest is not installed here: run pip install pytest, then python -m pytest")
        else:
            st.code(out.stdout.strip().splitlines()[-1] if out.stdout.strip() else out.stderr)
