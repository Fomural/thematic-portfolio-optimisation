# Data

## Where the data comes from

Weekly price bars from the **Interactive Brokers (IBKR) historical market data service**,
downloaded on **16 November 2026** (five years of weekly bars per asset, regular trading hours).
Only the closing price of each bar is used.

## Files

| File | Content |
|---|---|
| `raw/<TICKER>.json` | One file per asset: the weekly closing prices in time order, as returned by IBKR |
| `prices_weekly.csv` | The clean table used in all analyses: 223 rows (weeks) x 10 columns (assets) |

### Fields of a raw file

| Field | Meaning |
|---|---|
| `ticker`, `name` | Symbol and name of the asset |
| `ibkr_contract_id` | Interactive Brokers contract identifier, so the same instrument can be requested again |
| `first_bar` | Date of the first weekly bar stored in the file |
| `extra_bars` | Weeks that IBKR returned as two bars instead of one (see below) |
| `close` | Closing prices in US dollar, oldest first |

### Columns of `prices_weekly.csv`

`week_ending` is the Friday of the week. Every other column is the last closing price of that
week in US dollar (the Friday close, or the Thursday close when Friday was a holiday).

## Cleaning steps (`src/01_prepare_data.py`)

1. Rebuild the weekly calendar of every asset from `first_bar` to the download week and check
   that the number of weeks equals the number of prices in the file.
2. IBKR split one week into two bars for some assets (week of 10 April 2023 for URTH, IEF, GLD,
   ASML, IONQ and RGTI; week of 27 March 2023 for ITA). The last bar of the week is kept.
3. Keep the common period in which all ten assets trade: 12 August 2022 to 13 November 2026.
   The incomplete week of the download date is dropped.
4. Check for missing values, non-positive prices and gaps in the calendar.

## Notes

- Prices are adjusted for stock splits (for example the 10-for-1 NVIDIA split of June 2024), but
  **not** for dividends or coupons. Returns are therefore price returns.
- For NVDA and ITA, IBKR returns split-adjusted prices with many decimals; they were rounded to
  three decimals when saved. All other values are stored as received.
- D-Wave Quantum (QBTS) started trading under its own name on 8 August 2022; older bars belong to
  the SPAC it merged with and were not saved.
- To obtain the same data yourself: request weekly historical bars for the contract identifiers in
  the raw files through the IBKR API or Trader Workstation, or download weekly closes for the same
  tickers from any free provider (small differences in adjusted prices are possible).
