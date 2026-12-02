# courtside

a decision tool for one denver nuggets fan: for each home game within 30 days of dec 8, 2026, buy tickets now or wait, and which games to fit into a season budget.

## run it

needs [uv](https://docs.astral.sh/uv/). from this folder:

```
uv run streamlit run app.py
```

uv installs python 3.12 and the packages on first run. the app runs offline from the files in this folder.

## tests

```
uv run pytest
```

## data

ticket prices are seatgeek median listing prices collected daily from dec 1, 2026 into `data/prices.csv`; per-game inputs are in `games.csv`.
`fetch_prices.py` downloads new pulls and needs your own apify task and token in `~/.config/courtside/seatgeek.env` (the app does not); `uv run python data.py --help` lists the steps that rebuild the price table, freeze the dec 8 baseline and export the inputs for the excel check.
