# Third-party notices

## Index membership lists

The index membership lists in `src/mqlab/adapters/_index_members.py` come from
https://github.com/fja05680/sp500, which is distributed under the MIT licence:

```
MIT License

Copyright (c) 2019-2020 Farrell J. Aultman

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
```

## Market data

No market data is bundled with this repository, and no licence is claimed for any of it. The lab fetches data at run
time from sources that each have their own terms of use, which apply to that data and to your use of those services:

- Prices: Yahoo Finance, Alpaca, Tiingo, Massive, Dukascopy (FX), crypto exchanges (Binance, OKX, Hyperliquid,
  Deribit, Coinbase), Cboe VIX futures.
- SEC EDGAR filings.
- CFTC Commitments of Traders.
- ALFRED vintages and Treasury auction data.
- VIX-family indices, Treasury yields, credit spreads and the Federal Reserve meeting calendar.
- Power and gas markets, prediction and betting markets, DeFi pools and game economies (see `registry/coverage.json`
  and `docs/COVERAGE.md`).

- CRSP, through WRDS (optional; needs your own institution's subscription). CRSP data is licensed for academic,
  non-commercial research. The lab writes it only under `data/` (git-ignored); none of it is in this repository, and
  the published ledger replaces CRSP identifiers with a count. Only code and aggregated results (a Sharpe ratio, a
  cost total) are shared. Local copies are to be deleted when the affiliation with the subscribing institution ends.

Read each source's terms before running the lab.
