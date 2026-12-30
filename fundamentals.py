"""
Fundamental X-Ray engine — the data-verifiable slice of an equity teardown.

Pulls 4-5 years of annual statements + trailing quarters from Yahoo's public
fundamentals-timeseries API (plain requests via data_source, no crumb needed —
works for both US and NSE '.NS' tickers), then derives what an analyst would
actually compute by hand:

  - Revenue/profit trajectory and margin trend
  - Cash conversion (CFO vs reported PAT) — the classic accounting smell test
  - Balance sheet: leverage, interest coverage, current ratio, dilution
  - ROE level and direction
  - Valuation computed from raw statements (P/E, P/B, EV/EBITDA) and compared
    against the stock's OWN multi-year P/E history, not a generic benchmark

Everything here is deterministic and auditable. What this engine deliberately
does NOT claim to cover (no reliable free API exists): concall transcripts,
MD&A tone, promoter pledge / shareholding pattern deltas. The frontend surfaces
that gap honestly instead of papering over it.
"""
import datetime
import logging
import time

import pandas as pd

import data_source

_TS_URL = "https://query2.finance.yahoo.com/ws/fundamentals-timeseries/v1/finance/timeseries/{symbol}"

_ANNUAL_TYPES = [
    "annualTotalRevenue", "annualGrossProfit", "annualOperatingIncome",
    "annualNetIncome", "annualEBITDA", "annualDilutedEPS",
    "annualOperatingCashFlow", "annualFreeCashFlow", "annualCapitalExpenditure",
    "annualTotalDebt", "annualStockholdersEquity", "annualCashAndCashEquivalents",
    "annualCurrentAssets", "annualCurrentLiabilities", "annualAccountsReceivable",
    "annualInventory", "annualInterestExpense", "annualDilutedAverageShares",
    # Stand-ins: in December 2026 Yahoo began returning total revenue, EBITDA,
    # EPS and diluted shares empty, while these still have data.
    "annualOperatingRevenue", "annualNormalizedEBITDA", "annualOrdinarySharesNumber",
]
_QUARTERLY_TYPES = [
    "quarterlyTotalRevenue", "quarterlyNetIncome",
    "quarterlyOperatingIncome", "quarterlyDilutedEPS",
    "quarterlyOperatingRevenue", "quarterlyPbRatio",
]
_logged_empty: set = set()  # series already reported as empty by this process


def _fetch_timeseries(symbol: str) -> dict | None:
    """One batched call for all annual + quarterly series. {type: {date: value}},
    plus the reporting currency of each point as {"currency": {type: {date: code}}},
    or None when Yahoo didn't answer."""
    data = data_source.get_json_cached(
        f"fund2:{symbol}",  # new name: answers cached before the stand-ins were added lack them
        _TS_URL.format(symbol=symbol),
        {
            "symbol": symbol,
            "type": ",".join(_ANNUAL_TYPES + _QUARTERLY_TYPES),
            "period1": "946684800",  # 2000-01-01
            "period2": str(int(time.time())),
            "merge": "false",
        },
        fresh_ttl=data_source.FRESH_TTL["fundamentals"],
    )
    out: dict = {}
    currency: dict = {}
    if not data:
        return None
    for item in data.get("timeseries", {}).get("result", []):
        for key in item:
            if key in ("meta", "timestamp"):
                continue
            series = {}
            for point in item[key] or []:
                if point and point.get("reportedValue") is not None:
                    series[point["asOfDate"]] = point["reportedValue"].get("raw")
                    currency.setdefault(key, {})[point["asOfDate"]] = point.get("currencyCode")
            if series:
                out[key] = series
    empty = set(_ANNUAL_TYPES + _QUARTERLY_TYPES) - set(out) - _logged_empty
    if out and empty:  # a symbol with no statements at all is a fund or an index
        _logged_empty.update(empty)
        logging.getLogger(__name__).warning("Yahoo returned no data for: %s", ", ".join(sorted(empty)))
    if out:
        out["currency"] = currency
    return out


def _safe_div(a, b):
    if a is None or b in (None, 0):
        return None
    try:
        return a / b
    except ZeroDivisionError:
        return None


def _cagr(first, last, years):
    if not first or not last or first <= 0 or last <= 0 or years <= 0:
        return None
    return (last / first) ** (1 / years) - 1


def _pct(x, digits=1):
    return round(x * 100, digits) if x is not None else None


def _first(ts: dict, *names) -> dict:
    """The first of these series that has data. Whole series only: a trend must
    not switch definition halfway."""
    return next((ts[n] for n in names if ts.get(n)), {})


def _build_years(ts: dict) -> list:
    """Merge per-type series into one record per fiscal year (last 5)."""
    revenue = _first(ts, "annualTotalRevenue", "annualOperatingRevenue")
    ebitda = _first(ts, "annualEBITDA", "annualNormalizedEBITDA")
    shares = _first(ts, "annualDilutedAverageShares", "annualOrdinarySharesNumber")
    dates = sorted(ts.get("annualNetIncome") or revenue)[-5:]
    currency = _first(ts.get("currency", {}), "annualNetIncome", "annualTotalRevenue", "annualOperatingRevenue")
    years = []
    for d in dates:
        g = lambda t: ts.get(t, {}).get(d)
        rev, ni, equity = revenue.get(d), g("annualNetIncome"), g("annualStockholdersEquity")
        eps = g("annualDilutedEPS")
        y = {
            "date": d,
            "fiscal_year": d[:4],
            "currency": currency.get(d),
            "revenue": rev,
            "gross_profit": g("annualGrossProfit"),
            "operating_income": g("annualOperatingIncome"),
            "net_income": ni,
            "ebitda": ebitda.get(d),
            "eps": eps if eps is not None else _safe_div(ni, shares.get(d)),
            "ocf": g("annualOperatingCashFlow"),
            "fcf": g("annualFreeCashFlow"),
            "capex": g("annualCapitalExpenditure"),
            "debt": g("annualTotalDebt"),
            "equity": equity,
            "cash": g("annualCashAndCashEquivalents"),
            "current_assets": g("annualCurrentAssets"),
            "current_liabilities": g("annualCurrentLiabilities"),
            "receivables": g("annualAccountsReceivable"),
            "inventory": g("annualInventory"),
            "interest_expense": g("annualInterestExpense"),
            "shares": shares.get(d),
        }
        y["gross_margin"] = _safe_div(y["gross_profit"], rev)
        y["operating_margin"] = _safe_div(y["operating_income"], rev)
        y["net_margin"] = _safe_div(ni, rev)
        y["roe"] = _safe_div(ni, equity)
        y["debt_to_equity"] = _safe_div(y["debt"], equity)
        y["cash_conversion"] = _safe_div(y["ocf"], ni) if ni and ni > 0 else None
        y["current_ratio"] = _safe_div(y["current_assets"], y["current_liabilities"])
        y["interest_coverage"] = _safe_div(y["operating_income"], y["interest_expense"])
        years.append(y)
    # Growth and trends never compare figures reported in two currencies.
    return [y for y in years if y["currency"] == years[-1]["currency"]]


def _series(years, key):
    return [(y["fiscal_year"], y[key]) for y in years if y[key] is not None]


def _flags(years: list, trends: dict) -> tuple[list, list]:
    """Red / green flags an analyst would circle in the annual report."""
    red, green = [], []
    latest = years[-1]

    def add(bucket, severity, title, detail):
        bucket.append({"severity": severity, "title": title, "detail": detail})

    # --- Cash conversion: are reported profits backed by operating cash? ---
    cc = [y["cash_conversion"] for y in years[-3:] if y["cash_conversion"] is not None]
    if cc:
        avg_cc = sum(cc) / len(cc)
        if avg_cc < 0.7:
            add(red, "high", "Profits not converting to cash",
                f"Operating cash flow averaged {avg_cc:.2f} times net profit over the last {len(cc)} years. "
                "Less cash came in than the company reported as profit.")
        elif avg_cc >= 1.0:
            add(green, "good", "Cash-backed earnings",
                f"Operating cash flow averaged {avg_cc:.2f} times net profit over the last {len(cc)} years. "
                "The reported profit arrived as cash.")

    # --- Receivables growing faster than revenue ---
    rec = _series(years, "receivables")
    rev = _series(years, "revenue")
    if len(rec) >= 3 and len(rev) >= 3:
        rec_cagr = _cagr(rec[0][1], rec[-1][1], len(rec) - 1)
        rev_cagr = _cagr(rev[0][1], rev[-1][1], len(rev) - 1)
        if rec_cagr is not None and rev_cagr is not None and rec_cagr > rev_cagr + 0.10:
            add(red, "medium", "Receivables outpacing sales",
                f"The money customers owe grew {rec_cagr*100:.0f}% a year and revenue grew {rev_cagr*100:.0f}% a year. "
                "The company may be counting sales it hasn't been paid for yet.")

    # --- Leverage ---
    de = latest["debt_to_equity"]
    if de is not None:
        de_hist = _series(years, "debt_to_equity")
        rising = len(de_hist) >= 3 and de - de_hist[0][1] > 0.25
        if de > 2.0:
            add(red, "high", "Heavily leveraged balance sheet",
                f"Debt is {de:.2f} times shareholders' equity. With this much debt, "
                "a small fall in the value of the business is a large fall for shareholders.")
        elif de > 1.0 and rising:
            add(red, "medium", "Rising leverage",
                f"Debt rose from {de_hist[0][1]:.2f} to {de:.2f} times shareholders' equity over {len(de_hist)-1} years.")
        elif de < 0.3:
            add(green, "good", "Near debt-free",
                f"Debt is {de:.2f} times shareholders' equity, which is low.")
        elif len(de_hist) >= 3 and de_hist[0][1] - de > 0.25:
            add(green, "good", "Falling debt",
                f"Debt fell from {de_hist[0][1]:.2f} to {de:.2f} times shareholders' equity over {len(de_hist)-1} years.")

    # --- Interest coverage ---
    ic = latest["interest_coverage"]
    if ic is not None and ic > 0:
        if ic < 2.5:
            add(red, "high", "Thin interest coverage",
                f"Operating profit covers the interest bill {ic:.1f} times. A weak year could leave little after interest.")
        elif ic < 4:
            add(red, "medium", "Modest interest coverage",
                f"Operating profit covers the interest bill {ic:.1f} times. That leaves little room in a downturn.")

    # --- Free cash flow ---
    fcf = [y["fcf"] for y in years[-3:] if y["fcf"] is not None]
    if len(fcf) >= 2:
        neg = sum(1 for v in fcf if v < 0)
        if neg >= 2:
            add(red, "medium", "Persistently negative free cash flow",
                f"Free cash flow was negative in {neg} of the last {len(fcf)} years. "
                "That happens when a company is investing heavily, or when the business uses up cash.")
        elif all(v > 0 for v in fcf) and fcf[-1] > fcf[0]:
            add(green, "good", "Growing free cash flow",
                f"Free cash flow was positive in each of the last {len(fcf)} years, and it has grown.")

    # --- Dilution ---
    sh = _series(years, "shares")
    if len(sh) >= 3:
        sh_cagr = _cagr(sh[0][1], sh[-1][1], len(sh) - 1)
        if sh_cagr is not None and sh_cagr > 0.02:
            add(red, "medium", "Shareholder dilution",
                f"The number of shares grew {sh_cagr*100:.1f}% a year, so each share owns less of the company.")
        elif sh_cagr is not None and sh_cagr < -0.005:
            add(green, "good", "Share count shrinking",
                f"The number of shares fell {abs(sh_cagr)*100:.1f}% a year, so each share owns more of the company.")

    # --- Margin trajectory ---
    nm = _series(years, "net_margin")
    if len(nm) >= 3 and nm[0][1] is not None and nm[-1][1] is not None:
        delta_pp = (nm[-1][1] - nm[0][1]) * 100
        moved = f"from {nm[0][1]*100:.1f}% to {nm[-1][1]*100:.1f}% over {len(nm)-1} years"
        if delta_pp < -2:
            add(red, "medium", "Falling margin",
                f"Net margin fell {moved}. The company keeps less profit from each sale.")
        elif delta_pp > 2:
            add(green, "good", "Rising margin",
                f"Net margin rose {moved}. The company keeps more profit from each sale.")

    # --- ROE ---
    roe = _series(years, "roe")
    if roe:
        latest_roe = roe[-1][1]
        if latest_roe is not None:
            if latest_roe < 0.10:
                add(red, "medium", "Low return on equity",
                    f"Return on equity is {latest_roe*100:.1f}%. The company earns little on the money shareholders have in it.")
            elif latest_roe > 0.15 and len(roe) >= 3 and min(v for _, v in roe) > 0.13:
                add(green, "good", "Steady, high return on equity",
                    f"Return on equity is {latest_roe*100:.1f}%, and it stayed above 13% in every year shown.")
            if len(roe) >= 3 and roe[0][1] - latest_roe > 0.05:
                add(red, "medium", "Falling return on equity",
                    f"Return on equity fell from {roe[0][1]*100:.1f}% to {latest_roe*100:.1f}% over {len(roe)-1} years.")
    return red, green


def _health_score(years: list, trends: dict, red: list) -> dict:
    """0-100 composite: growth / profitability / cash quality / balance sheet, 25 each."""
    latest = years[-1]

    def bucket(value, thresholds):
        """thresholds: list of (min_value, points) descending."""
        if value is None:
            return 12  # unknown ≠ bad; score midpoint
        for t, pts in thresholds:
            if value >= t:
                return pts
        return 0

    growth = bucket(trends.get("revenue_cagr"), [(0.15, 25), (0.10, 20), (0.05, 14), (0.0, 8)])
    profitability = bucket(latest["roe"], [(0.20, 25), (0.15, 21), (0.10, 14), (0.05, 7)])
    cc = [y["cash_conversion"] for y in years[-3:] if y["cash_conversion"] is not None]
    cash_quality = bucket(sum(cc) / len(cc) if cc else None,
                          [(1.1, 25), (0.9, 21), (0.7, 13), (0.5, 6)])
    de = latest["debt_to_equity"]
    balance = 12
    if de is not None:
        balance = 25 if de < 0.3 else 20 if de < 0.7 else 13 if de < 1.5 else 5
    ic = latest["interest_coverage"]
    if ic is not None and 0 < ic < 3:
        balance = min(balance, 8)

    total = growth + profitability + cash_quality + balance
    # High-severity red flags cap the score — a great grower with fake cash isn't an A.
    if any(f["severity"] == "high" for f in red):
        total = min(total, 55)
    grade = ("A+" if total >= 85 else "A" if total >= 75 else "B" if total >= 60
             else "C" if total >= 45 else "D")
    return {
        "score": total, "grade": grade,
        "components": {"growth": growth, "profitability": profitability,
                       "cash_quality": cash_quality, "balance_sheet": balance},
    }


_RATIO_FIELDS = ("market_cap", "pe", "eps_ttm", "eps_basis", "pb", "ev_ebitda", "pe_hist_avg",
                 "premium_to_own_history_pct", "fair_price_at_hist_pe")


def _live(symbol: str) -> tuple:
    """(price, currency) from the quote, or (None, None) when it isn't live: the
    out-of-date fallback is an old close. Currency is None when Yahoo doesn't say."""
    quote = data_source.get_quote(symbol)
    if quote.get("stale") or not quote.get("regularMarketPrice"):
        return None, None
    return quote["regularMarketPrice"], quote.get("currency")


def _closes(symbol: str) -> pd.Series | None:
    """Five years of closes, or None when they couldn't be loaded."""
    try:
        return data_source.get_close_series(symbol, "5y", strict=True)
    except data_source.HistoryFailed:
        return None


def _close_near(closes: pd.Series, date: str):
    """Last close within a week of a date, or None."""
    target, week = pd.Timestamp(date), pd.Timedelta(days=7)
    window = closes[(closes.index >= target - week) & (closes.index <= target + week)] if len(closes) else closes
    return float(window.iloc[-1]) if len(window) else None


def _same_share(ts: dict, closes: pd.Series, latest: dict) -> bool:
    """Whether the filings count the share that's listed. Berkshire's count class A
    shares, and many US listings stand for several foreign shares. Yahoo's own P/B
    at the year end shows it: ours is then out by the same multiple."""
    theirs = ts.get("quarterlyPbRatio", {}).get(latest["date"])
    ours = _safe_div(_close_near(closes, latest["date"]), _safe_div(latest["equity"], latest["shares"]))
    # Theirs uses the quarter before, so allow for a quarter's change in book value.
    return not theirs or not ours or 1 / 1.5 < ours / theirs < 1.5


_LATER = " Try again in a few minutes."  # ends the reason for every gap that will pass


def _valuation(symbol: str, years: list, ts: dict) -> dict:
    """P/E, P/B, EV/EBITDA from raw statements; P/E vs the stock's own history.
    Per-share figures are converted to the quote's currency first."""
    price, currency = _live(symbol)
    latest = years[-1]
    shares, reported = latest["shares"], latest["currency"]
    closes = _closes(symbol)

    fx, fx_closes, reason = 1.0, None, None
    in_minor_units = data_source.MINOR_UNITS.get(currency, "") == reported
    if price is None:
        reason = "We couldn't get a live price, so there's no P/E, P/B, or EV/EBITDA." + _LATER
    elif not currency:
        reason = "We couldn't tell which currency this listing trades in, so there's no P/E, P/B, or EV/EBITDA." + _LATER
    elif closes is None:  # without them the share count can't be checked either
        reason = "We couldn't load this stock's past prices, so there's no P/E, P/B, or EV/EBITDA." + _LATER
    elif in_minor_units:
        fx = 100.0
    elif reported != currency:
        # Only an Indian listing is sure to be the company's own ordinary share.
        if not symbol.endswith((".NS", ".BO")):
            reason = (
                f"The company reports in {reported or 'an unknown currency'} and this listing trades in {currency}. "
                "We don't know how many of its shares one listed unit stands for, "
                "so there's no P/E, P/B, or EV/EBITDA.")
        else:
            pair = f"{reported}{currency}=X"
            fx, fx_closes = _live(pair)[0], _closes(pair)
            if not fx or fx_closes is None:
                reason = (f"The company reports in {reported} and we couldn't get the exchange rate to {currency}, "
                          "so there's no P/E, P/B, or EV/EBITDA." + _LATER)
    if not reason and (reported == currency or in_minor_units) and not _same_share(ts, closes / fx, latest):
        reason = ("The share count in the filings doesn't match this listing, so there's no P/E, P/B, or EV/EBITDA. "
                  "That happens when a company has more than one kind of share, "
                  "or when one listed unit stands for several shares.")
    known = {"price": price, "currency": currency, "statement_currency": reported,
             "fx_rate": fx if reported != currency and not reason else None, "unavailable_reason": reason}
    if reason:
        return {**known, **dict.fromkeys(_RATIO_FIELDS), "pe_history": [], "verdict": reason}

    # TTM EPS: last 4 quarters of net income / shares; fallback annual EPS.
    # Yahoo skips some Indian quarters, so check the four are in a row (9 months
    # from first to last) and newer than the annual report.
    q_ni = sorted(ts.get("quarterlyNetIncome", {}).items())[-4:]
    in_a_row = len(q_ni) == 4 and q_ni[-1][0] >= latest["date"] and (
        datetime.date.fromisoformat(q_ni[-1][0]) - datetime.date.fromisoformat(q_ni[0][0])).days <= 290
    q_ccy = ts["currency"].get("quarterlyNetIncome", {})
    ttm_eps, eps_basis = None, None
    if in_a_row and shares and all(q_ccy.get(d) == reported for d, _ in q_ni):
        ttm_eps = sum(v for _, v in q_ni) / shares * fx
        eps_basis = "TTM"
    elif latest["eps"]:
        ttm_eps, eps_basis = latest["eps"] * fx, f"FY{latest['fiscal_year']}"

    pe = _safe_div(price, ttm_eps) if ttm_eps and ttm_eps > 0 else None
    book_ps = _safe_div(latest["equity"], shares)
    book_ps = book_ps * fx if book_ps is not None else None
    pb = _safe_div(price, book_ps) if book_ps and book_ps > 0 else None

    market_cap = price * shares if price and shares else None
    ev = None
    if market_cap is not None:
        ev = market_cap + ((latest["debt"] or 0) - (latest["cash"] or 0)) * fx
    ev_ebitda = _safe_div(ev, latest["ebitda"] * fx) if latest["ebitda"] and latest["ebitda"] > 0 else None

    # Historical P/E: price at each fiscal year-end vs that year's EPS, converted
    # at that year's exchange rate
    pe_history = []
    for y in years:
        if not y["eps"] or y["eps"] <= 0:
            continue
        close = _close_near(closes, y["date"])
        rate = fx if fx_closes is None else _close_near(fx_closes, y["date"])
        if close and rate:
            pe_history.append({"fiscal_year": y["fiscal_year"], "pe": round(close / (y["eps"] * rate), 1)})

    pe_hist_avg = (round(sum(p["pe"] for p in pe_history) / len(pe_history), 1)
                   if pe_history else None)
    premium_pct = None
    if pe and pe_hist_avg:
        premium_pct = round((pe / pe_hist_avg - 1) * 100, 1)

    fair_price = round(pe_hist_avg * ttm_eps, 2) if pe_hist_avg and ttm_eps and ttm_eps > 0 else None

    if premium_pct is None:
        verdict = "There isn't enough history to compare this P/E with the company's own average."
    elif premium_pct > 25:
        verdict = (f"The P/E is {premium_pct:.0f}% above its own {len(pe_history)}-year average. "
                   "Buyers are paying more for each unit of profit than they usually have.")
    elif premium_pct > 5:
        verdict = f"The P/E is {premium_pct:.0f}% above its own {len(pe_history)}-year average."
    elif premium_pct > -15:
        verdict = f"The P/E is close to its own {len(pe_history)}-year average."
    else:
        verdict = (f"The P/E is {abs(premium_pct):.0f}% below its own {len(pe_history)}-year average. "
                   "Buyers may expect profits to fall, or the price may have dropped more than profits have.")

    return {
        **known,
        "market_cap": market_cap,
        "pe": round(pe, 1) if pe else None,
        "eps_ttm": round(ttm_eps, 2) if ttm_eps else None,
        "eps_basis": eps_basis,
        "pb": round(pb, 2) if pb else None,
        "ev_ebitda": round(ev_ebitda, 1) if ev_ebitda else None,
        "pe_history": pe_history,
        "pe_hist_avg": pe_hist_avg,
        "premium_to_own_history_pct": premium_pct,
        "fair_price_at_hist_pe": fair_price,
        "verdict": verdict,
    }


def _quarterly_momentum(ts: dict) -> dict | None:
    """Latest quarter vs same quarter last year — is the engine accelerating?"""
    out = {}
    for keys, label in [(("quarterlyTotalRevenue", "quarterlyOperatingRevenue"), "revenue_yoy"),
                        (("quarterlyNetIncome",), "net_income_yoy")]:
        pts = sorted(_first(ts, *keys).items())
        if len(pts) < 5:
            continue
        latest_date, latest_val = pts[-1]
        # same quarter last year = closest point 350-380 days earlier
        ld = datetime.date.fromisoformat(latest_date)
        prior = [v for d, v in pts
                 if 350 <= (ld - datetime.date.fromisoformat(d)).days <= 380]
        if prior and prior[-1] and latest_val is not None:
            out[label] = _pct((latest_val - prior[-1]) / abs(prior[-1]))
            out["latest_quarter"] = latest_date
    return out or None


def get_fundamentals(symbol: str) -> dict:
    try:
        ts = _fetch_timeseries(symbol)
        years = _build_years(ts or {})
        if ts is None or (ts and not years):
            return {"error": "We couldn't load this company's statements." + _LATER, "failed": True}
        if len(years) < 2:
            return {"error": "There aren't two years of statements for this symbol. "
                             "That's normal for funds, indices, and new listings."}

        rev = _series(years, "revenue")
        ni = _series(years, "net_income")
        trends = {
            "window_years": len(years) - 1,
            "revenue_cagr": _cagr(rev[0][1], rev[-1][1], len(rev) - 1) if len(rev) >= 2 else None,
            "profit_cagr": _cagr(ni[0][1], ni[-1][1], len(ni) - 1) if len(ni) >= 2 else None,
        }
        red, green = _flags(years, trends)
        health = _health_score(years, trends, red)
        valuation = _valuation(symbol, years, ts)

        return {
            "symbol": symbol,
            "failed": (valuation["unavailable_reason"] or "").endswith(_LATER),  # see data_source.HISTORY_FAILED
            "years": [
                {**{k: y[k] for k in (
                    "fiscal_year", "currency", "revenue", "net_income", "ocf", "fcf",
                    "debt", "equity", "shares")},
                 "eps": round(y["eps"], 2) if y["eps"] is not None else None,
                 "gross_margin": _pct(y["gross_margin"]),
                 "operating_margin": _pct(y["operating_margin"]),
                 "net_margin": _pct(y["net_margin"]),
                 "roe": _pct(y["roe"]),
                 "debt_to_equity": round(y["debt_to_equity"], 2) if y["debt_to_equity"] is not None else None,
                 "cash_conversion": round(y["cash_conversion"], 2) if y["cash_conversion"] is not None else None,
                 "current_ratio": round(y["current_ratio"], 2) if y["current_ratio"] is not None else None,
                 "interest_coverage": round(y["interest_coverage"], 1) if y["interest_coverage"] is not None else None,
                 } for y in years
            ],
            "trends": {
                "window_years": trends["window_years"],
                "revenue_cagr_pct": _pct(trends["revenue_cagr"]),
                "profit_cagr_pct": _pct(trends["profit_cagr"]),
            },
            "quarterly_momentum": _quarterly_momentum(ts),
            "red_flags": red,
            "green_flags": green,
            "health": health,
            "valuation": valuation,
            "not_covered": [
                "what managers say on earnings calls", "changes in the wording of annual reports",
                "changes in who owns the company or in the shares they've pledged",
            ],
        }
    except Exception:
        logging.getLogger(__name__).exception("engine failure")
        return {"error": "Fundamentals are unavailable for this symbol right now.", "failed": True}
