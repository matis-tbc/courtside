# courtside

a decision tool for one denver nuggets fan: for each home game within 30 days of dec 8, 2026, buy tickets now or wait, and which games to fit into a season budget.

## run it

with [uv](https://docs.astral.sh/uv/), from this folder (uv installs python 3.12 and the packages on first run):

```
uv run streamlit run app.py
```

or with python 3.12 or 3.13 and pip:

```
python -m venv .venv
source .venv/bin/activate        # windows: .venv\Scripts\activate
pip install -r requirements.txt
streamlit run app.py
```

the app opens in your browser and runs offline from the files in this folder. tests: `uv run pytest`, or `pip install pytest` then `python -m pytest`.

## data

ticket prices are seatgeek median listing prices collected daily from dec 1, 2026 into `data/prices.csv`; per-game inputs are in `games.csv`.
`fetch_prices.py` downloads new pulls and needs your own apify task and token in `~/.config/courtside/seatgeek.env` (the app does not); `uv run python data.py --help` lists the steps that rebuild the price table, freeze the dec 8 baseline and export the inputs for the excel check.
`forward_test.py` is a forward test written on dec 6: it fixes the settings of the current model and a refined one (the whole drop in the last 3 days, price swings without extreme one-day jumps) before any dec 7 or dec 8 price exists, then checks both against those later prices with the same pass rule as the backtest (`uv run python forward_test.py`).
