"""
Step 1 - Turn the raw Interactive Brokers data into one clean price table.

Input : data/raw/<TICKER>.json   weekly closing prices exactly as downloaded
Output: data/prices_weekly.csv   one row per week, one column per asset

Each raw file stores the weekly closes in time order, the date of its first bar
and a list of "extra" bars. Interactive Brokers normally returns one bar per
week, but for a few assets it splits one week into two bars (for example
2023-04-10 and 2023-04-13). We rebuild the calendar, check that it matches the
number of prices exactly, and keep the LAST close of every week (the Friday close).
"""
import json

import pandas as pd

from common import DATA, TICKERS

LAST_BAR = pd.Timestamp("2026-11-16")       # the (incomplete) week in which the data was downloaded
SAMPLE_START = pd.Timestamp("2022-08-12")   # first week in which all ten assets trade (QBTS listed 8 Aug 2022)
SAMPLE_END = pd.Timestamp("2026-11-13")     # last complete week


def monday_of(date):
    """Monday of the week that contains `date`."""
    date = pd.Timestamp(date)
    return date - pd.Timedelta(days=date.weekday())


def weekly_series(raw):
    """Rebuild the bar calendar of one asset and return its Friday-close series."""
    first_week = monday_of(raw["first_bar"])
    weeks = pd.date_range(first_week, monday_of(LAST_BAR), freq="7D")
    # one (week, order-within-week) key per bar; extra bars come second in their week
    bars = [(week, 0) for week in weeks] + [(monday_of(d), 1) for d in raw["extra_bars"]]
    bars.sort()
    if len(bars) != len(raw["close"]):
        raise ValueError(f"{raw['ticker']}: expected {len(bars)} bars, file has {len(raw['close'])}")
    series = pd.Series(raw["close"], index=pd.MultiIndex.from_tuples(bars, names=["week", "part"]))
    friday_close = series.groupby(level="week").last()          # last bar of each week
    friday_close.index = friday_close.index + pd.Timedelta(days=4)   # label weeks by their Friday
    return friday_close.rename(raw["ticker"])


def main():
    columns = []
    for ticker in TICKERS:
        raw = json.loads((DATA / "raw" / f"{ticker}.json").read_text())
        columns.append(weekly_series(raw))
    prices = pd.concat(columns, axis=1).loc[SAMPLE_START:SAMPLE_END]
    prices.index.name = "week_ending"

    # ---- quality checks ---------------------------------------------------
    assert prices.notna().all().all(), "missing prices in the common sample"
    assert (prices > 0).all().all(), "non-positive price found"
    assert prices.index.is_monotonic_increasing and prices.index.is_unique
    assert (prices.index.to_series().diff().dropna() == pd.Timedelta(days=7)).all(), "gap in weekly calendar"

    prices.to_csv(DATA / "prices_weekly.csv", float_format="%.4f")
    print(f"Saved data/prices_weekly.csv: {prices.shape[0]} weeks x {prices.shape[1]} assets")
    print(f"  from {prices.index[0].date()} to {prices.index[-1].date()}")
    print(prices.iloc[[0, -1]].T.round(2).to_string())


if __name__ == "__main__":
    main()
