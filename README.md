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
