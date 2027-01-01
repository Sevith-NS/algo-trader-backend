"""Event-driven backtester, ported from the standalone desktop tester.

The engines (`engine`, `riskengine`, `swingpro`), the TradingView-equivalent
indicators and the strategy registry started as the desktop code, with the same
costs and the same pessimistic stop-before-target convention. The fills have
been corrected since (gaps, trailing stops, entries at the next open), so a
result here no longer matches the desktop tester bar for bar.

What is new is the plumbing around them: `data` pulls bars from the platform's
own market-data layer instead of yfinance, `analysis` adds the out-of-sample,
walk-forward and Monte Carlo passes, and `service` turns a request from the
Terminal into JSON.
"""
