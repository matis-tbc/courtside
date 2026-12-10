# courtside

a decision tool for one denver nuggets fan: for each home game within 30 days of dec 8, 2026, buy tickets now or wait, and which games to fit into a season budget.

demo video (12 min): https://www.youtube.com/watch?v=K7zsYVS-IH8

## run it

with [uv](https://docs.astral.sh/uv/), from this folder (uv installs python 3.12 and the packages on first run):

```
uv run streamlit run app.py
```

or with python 3.12 and pip:

```
python -m venv .venv
source .venv/bin/activate        # windows: .venv\Scripts\activate
pip install -r requirements.txt
streamlit run app.py
```

the app opens in your browser and runs offline from the files in this folder. tests: `uv run pytest`, or `pip install pytest` then `python -m pytest`.

## data

ticket prices are seatgeek median listing prices collected daily from dec 1 to dec 8, 2026 into `data/prices.csv`. the app models every decision as of dec 8 (the frozen baseline in `data/baseline_2026-12-08.csv`), so "today" in the app means dec 8, 2026. per-game inputs are in `games.csv`.
the raw daily downloads (`data/snapshots/`) are not in the repo, so leave `data/prices.csv` and the baseline files as they are: `data.py build` and `freeze` rebuild them only from those downloads, and `fetch_prices.py` needs your own apify task and token in `~/.config/courtside/seatgeek.env` (the app needs neither). `uv run python data.py --help` lists the steps.
the excel check, `courtside-excel.xlsx` (in the submitted zip, not on github), re-solves the season plan in excel solver from `data/baseline_inputs.csv`; open it and follow its first sheet. the workbook and `baseline_inputs.csv` both use the dec 8 demo fan: $180 for a regular game and star players at 1.0 (sidebar), haliburton's chance to play at 0.9 (dec 27 pacers, "one game up close" tab), everything else at its default. check 1 in the app re-solves the same file in python. `uv run python data.py export --x 180 --care-star 1 --p-star 18494787=0.9` prints the same numbers; add `--force` to rewrite `baseline_inputs.csv` (other settings change it, and check 1 then fails).
`forward_test.py` is a forward test written on dec 6: it fixes the settings of the current model and a refined one (the whole drop in the last 3 days, price swings without extreme one-day jumps) before any dec 7 or dec 8 price exists, then checks both against those later prices with the same pass rule as the backtest (`uv run python forward_test.py`).
