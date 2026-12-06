import sys

import data
import engine

# frozen dec 6 (d56): never change after seeing dec 7 or dec 8 prices
FROZEN = "2026-12-06 from data/prices.csv through the 2026-12-06T16:01Z pull"
MODELS = {
    "current (60% of the drop in the last 3 days, measured swings)":
        engine.Market(decline=0.35, late_share=0.6, sigma_early=0.0949, sigma_late=0.1141),
    "refined (all of the drop in the last 3 days, swings without extreme jumps)":
        engine.Market(decline=0.35, late_share=1.0, sigma_early=0.0687, sigma_late=0.1145),
}

start = sys.argv[1] if len(sys.argv) > 1 else "2026-12-06"
end = sys.argv[2] if len(sys.argv) > 2 else "2026-12-08"
if start >= end:
    sys.exit(f"start {start} must be before end {end}")
prices = data.load_prices()
print(f"forward test {start} -> {end}; settings frozen {FROZEN}")
print("pass rule (same as check 10): 70 to 90% of real prices inside the 80% range, mean log error within 0.05")
for name, market in MODELS.items():
    r = data.backtest(prices, market, start=start, end=end)
    if not r["n"]:
        print(f"{name}: no games with prices on both days")
        continue
    print(f"{name}: {r['n']} games, {r['coverage']:.0%} inside, mean log error {r['mean_log_error']:+.3f}, "
          f"{'pass' if r['passed'] else 'fail'}")
