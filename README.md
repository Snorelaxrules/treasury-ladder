# treasury-ladder

A Python backtester that asks: **does a Treasury bond ladder beat rolling T-bills or a single
5-year bond?** It uses historical U.S. Treasury yield curves from FRED (about 1982 to today).

## Setup

```bash
python3.11 -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"
cp .env.example .env   # then put your FRED API key in .env
```

## Data

`ladder.data.load_curves()` returns daily Treasury yields from FRED: 11 maturities from 1 month
to 30 years, 1962 to today, in percent. The first run downloads them through the FRED API (it
needs `FRED_API_KEY` in `.env`) and saves `data/raw/fredgraph.csv`. Later runs read that file, which never updates by itself: if its newest date is more than 14 days
old, `load_curves` prints a `StaleDataWarning`. Pass `refresh=True` to download again.
Tests never touch the network; they read the small frozen samples in `tests/fixtures/`.

No API key? Open
[this link](https://fred.stlouisfed.org/graph/fredgraph.csv?id=DGS1MO,DGS3MO,DGS6MO,DGS1,DGS2,DGS3,DGS5,DGS7,DGS10,DGS20,DGS30)
in a browser and save the file as `data/raw/fredgraph.csv`. FRED blocks scripts from that link,
so the code never downloads it itself.

## Run checks

```bash
pytest               # tests
ruff check .         # lint
ruff format .        # auto-format (CI runs `ruff format --check .`)
```

## Layout

```
src/ladder/
  data.py        download yields from FRED
  clean.py       tidy raw yields
  curve.py       build a full yield curve per date
  pricing.py     bond price <-> yield
  portfolio.py   holdings, cash, cash flows
  engine.py      step a strategy through history
  metrics.py     summarize results
  scenarios.py   named test periods
  strategies/
    ladder.py      bond ladder
    tbill_roll.py  rolling T-bills
    bullet.py      single 5-year bond
tests/
```

## Finance assumptions

<!-- Add each assumption here as the project makes it. -->
