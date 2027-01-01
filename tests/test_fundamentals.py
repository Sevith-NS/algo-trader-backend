"""The fundamentals engine against Yahoo's real answers from 24 December 2026.

Each file in fixtures/ holds one symbol's statements, quote and the daily closes
around its year ends. Only the Yahoo calls are stubbed. The expected figures were
worked out by hand from the same files.
"""
import json
import logging
import pathlib
import re

import pandas as pd
import pytest

import ai_guard
import data_source
import fundamentals
from conftest import auth

FIXTURES = pathlib.Path(__file__).parent / "fixtures"


def load(symbol):
    return json.loads((FIXTURES / f"yahoo_{symbol}.json").read_text())


def series(saved, name):
    """The mutable point list for one statement line."""
    return next(r for r in saved["statements"]["timeseries"]["result"] if r["meta"]["type"][0] == name)


@pytest.fixture()
def yahoo(monkeypatch):
    """Serves the saved answers. A test may edit yahoo[symbol] first."""
    saved = {s: load(s) for s in ("AAPL", "RELIANCE.NS", "INFY.NS", "TCS.NS", "TSM", "BRK-B", "USDINR=X")}

    def get_json(key, url, params=None, fresh_ttl=0):
        data, asked = saved.get(params["symbol"], {}).get("statements"), params["type"].split(",")
        if not data:
            return None
        return {"timeseries": {"result": [r for r in data["timeseries"]["result"] if r["meta"]["type"][0] in asked]}}

    def get_history(symbol, period="1y", strict=False):
        closes = saved.get(symbol, {}).get("closes")
        return pd.DataFrame({"Close": list(closes.values())}, index=pd.to_datetime(list(closes))) if closes else pd.DataFrame()

    monkeypatch.setattr(data_source, "get_json_cached", get_json)
    monkeypatch.setattr(data_source, "get_history", get_history)
    monkeypatch.setattr(data_source, "get_quote",
                        lambda s: saved[s]["quote"] if s in saved else {"error": "Market data temporarily unavailable."})
    return saved


# ------------------------------------------------- statements Yahoo emptied ---

@pytest.mark.parametrize("symbol,revenue,eps,pe,pb,ev_ebitda", [
    ("AAPL", 478834e6, 9.10, 37.6, 44.39, 29.3),
    ("RELIANCE.NS", 10572190e6, 59.69, 20.4, 1.85, 9.6),
    ("TCS.NS", 2670210e6, 136.01, 17.5, 8.43, 12.0),
])
def test_statements_load_when_yahoo_empties_the_total_revenue_series(yahoo, symbol, revenue, eps, pe, pb, ev_ebitda):
    out = fundamentals.get_fundamentals(symbol)
    assert "error" not in out
    assert [y["fiscal_year"] for y in out["years"]] == ["2023", "2024", "2025", "2026"]
    assert out["years"][-1]["revenue"] == revenue
    assert out["years"][-1]["eps"] == eps  # worked out from income and shares
    v = out["valuation"]
    assert (v["pe"], v["pb"], v["ev_ebitda"], v["eps_basis"]) == (pe, pb, ev_ebitda, "TTM")
    assert len(v["pe_history"]) == 4 and v["unavailable_reason"] is None


def test_quarterly_revenue_growth_uses_the_series_that_still_has_data(yahoo):
    # 114,477 against 102,466 million a year earlier
    assert fundamentals.get_fundamentals("AAPL")["quarterly_momentum"]["revenue_yoy"] == 11.7


def test_a_quarter_missing_from_the_feed_is_not_summed_as_a_full_year(yahoo):
    """Yahoo has no September 2025 quarter for Reliance. If the newest quarter
    were March, the last four points would span more than a year."""
    points = series(yahoo["RELIANCE.NS"], "quarterlyNetIncome")["quarterlyNetIncome"]
    points[:] = [{**points[0], "asOfDate": "2025-03-31"}] + points[:3]
    v = fundamentals.get_fundamentals("RELIANCE.NS")["valuation"]
    assert v["eps_basis"] == "FY2026" and v["eps_ttm"] == 59.69


def test_an_emptied_series_is_logged_once_without_the_symbol(yahoo, monkeypatch, caplog):
    monkeypatch.setattr(fundamentals, "_logged_empty", set())
    with caplog.at_level(logging.WARNING, logger="fundamentals"):
        fundamentals.get_fundamentals("AAPL")
        fundamentals.get_fundamentals("AAPL")
    lines = [r.getMessage() for r in caplog.records if "annualTotalRevenue" in r.getMessage()]
    assert len(lines) == 1 and "AAPL" not in lines[0]


def test_a_failed_or_broken_feed_is_not_blamed_on_the_symbol(yahoo):
    yahoo["DOWN"] = {"statements": None}
    yahoo["FUND"] = {"statements": {"timeseries": {"result": [], "error": None}}}
    for name in ("annualNetIncome", "annualOperatingRevenue"):
        series(yahoo["AAPL"], name).pop(name)
    assert "couldn't load" in fundamentals.get_fundamentals("DOWN")["error"]
    assert "couldn't load" in fundamentals.get_fundamentals("AAPL")["error"]
    assert "normal for funds" in fundamentals.get_fundamentals("FUND")["error"]


# ------------------------------------------------------------- currencies ---

def test_infosys_ratios_convert_dollar_statements_to_rupees(yahoo):
    out = fundamentals.get_fundamentals("INFY.NS")
    v = out["valuation"]
    # 3,302m dollars over four quarters / 4,046.9m shares x 92.835 = 75.75 rupees a share
    assert (v["eps_ttm"], v["pe"], v["pb"], v["ev_ebitda"]) == (75.75, 14.6, 4.93, 9.4)
    assert (v["currency"], v["statement_currency"], v["fx_rate"]) == ("INR", "USD", 92.835)
    assert v["market_cap"] == pytest.approx(1106.0 * 4046940812)
    assert out["years"][-1]["currency"] == "USD" and out["years"][-1]["eps"] == 0.82


def test_past_pe_uses_the_exchange_rate_of_that_year(yahoo):
    by_year = {p["fiscal_year"]: p["pe"] for p in fundamentals.get_fundamentals("INFY.NS")["valuation"]["pe_history"]}
    # last closes by 7 April 2023: 1,421.90 rupees and 81.8313 rupees a dollar, on 0.7207 dollars a share
    assert by_year["2023"] == 24.1


def test_a_london_share_quoted_in_pence_is_measured_in_pounds(yahoo):
    """Yahoo quotes London in pence (GBp) and the statements are in pounds. Apple's
    figures stand in, so the ratios must come out the same as Apple's."""
    saved = json.loads(json.dumps(yahoo["AAPL"]).replace('"USD"', '"GBP"'))
    saved["quote"].update(currency="GBp", regularMarketPrice=34243.0)
    saved["closes"] = {day: close * 100 for day, close in saved["closes"].items()}
    yahoo["TSCO.L"] = saved
    v, apple = (fundamentals.get_fundamentals(s)["valuation"] for s in ("TSCO.L", "AAPL"))
    for ratio in ("pe", "pb", "ev_ebitda", "pe_history", "pe_hist_avg"):
        assert v[ratio] == apple[ratio], ratio
    assert (v["currency"], v["fx_rate"], v["eps_ttm"]) == ("GBp", 100.0, 909.53)


def _no_ratios(v):
    return (v["unavailable_reason"] and v["verdict"] == v["unavailable_reason"] and v["pe_history"] == []
            and all(v[k] is None for k in ("market_cap", "pe", "eps_ttm", "pb", "ev_ebitda", "pe_hist_avg",
                                           "premium_to_own_history_pct", "fair_price_at_hist_pe")))


def test_no_rate_means_no_ratio_and_a_reason(yahoo):
    del yahoo["USDINR=X"]
    out = fundamentals.get_fundamentals("INFY.NS")
    assert _no_ratios(out["valuation"])
    assert "exchange rate" in out["valuation"]["unavailable_reason"]
    assert out["years"][-1]["revenue"] == 20158e6  # the statements still show


@pytest.mark.parametrize("missing, says", [("INFY.NS", "past prices"), ("USDINR=X", "exchange rate")])
def test_past_prices_that_could_not_load_are_not_a_short_history(yahoo, monkeypatch, missing, says):
    """Without them the share count can't be checked against the listing either."""
    history = data_source.get_history

    def loses_one(symbol, period="1y", strict=False):
        if symbol == missing and strict:
            raise data_source.HistoryFailed(symbol)
        return history(symbol, period, strict)
    monkeypatch.setattr(data_source, "get_history", loses_one)
    out = fundamentals.get_fundamentals("INFY.NS")
    assert _no_ratios(out["valuation"]) and says in out["valuation"]["unavailable_reason"]
    assert out["years"] and out["failed"]


def test_only_a_gap_that_will_pass_marks_the_answer_as_failed(yahoo, monkeypatch):
    """The desk and the Deep Dive share what they write for the day, but not when it was written around such a gap."""
    assert not fundamentals.get_fundamentals("AAPL")["failed"]
    assert not fundamentals.get_fundamentals("TSM")["failed"]  # never has ratios
    yahoo["NIFTYBEES.NS"] = {"statements": {"timeseries": {"result": []}}}
    fund = fundamentals.get_fundamentals("NIFTYBEES.NS")
    assert "normal for funds" in fund["error"] and "failed" not in fund
    yahoo["AAPL"]["quote"] = {"error": "Market data temporarily unavailable."}
    assert fundamentals.get_fundamentals("AAPL")["failed"]
    monkeypatch.setattr(fundamentals, "_fetch_timeseries", lambda symbol: None)
    assert fundamentals.get_fundamentals("AAPL")["failed"]


def test_an_xray_that_says_try_again_can_be_tried_again(client, yahoo):
    def kept():
        return client.get("/api/fundamentals?symbol=AAPL", headers=auth()).headers["cache-control"]
    assert kept() == "private, max-age=3600"
    yahoo["AAPL"]["quote"] = {"error": "Market data is unavailable right now."}
    assert kept() == "private, max-age=60"


def test_us_listing_of_a_foreign_company_has_no_ratio(yahoo):
    """One TSM unit stands for five Taiwan shares, and the feed doesn't say so."""
    v = fundamentals.get_fundamentals("TSM")["valuation"]
    assert _no_ratios(v) and "TWD" in v["unavailable_reason"]
    assert v["price"] == 349.85


def test_share_count_of_another_share_class_gives_no_ratio(yahoo):
    """Berkshire's filings count class A shares, worth 1,500 class B shares each,
    which would give BRK-B a P/E of 0.01."""
    v = fundamentals.get_fundamentals("BRK-B")["valuation"]
    assert _no_ratios(v) and "share count" in v["unavailable_reason"]


def test_matching_share_count_keeps_the_ratios(yahoo):
    """The same filings counted in class B shares agree with Yahoo's own P/B."""
    for p in series(yahoo["BRK-B"], "annualOrdinarySharesNumber")["annualOrdinarySharesNumber"]:
        p["reportedValue"]["raw"] *= 1500
    v = fundamentals.get_fundamentals("BRK-B")["valuation"]
    assert (v["pe"], v["pb"], v["unavailable_reason"]) == (16.4, 1.76, None)


def test_a_price_in_an_unknown_currency_gives_no_ratios(yahoo):
    yahoo["TSM"]["quote"]["currency"] = None
    v = fundamentals.get_fundamentals("TSM")["valuation"]
    assert _no_ratios(v) and "which currency" in v["unavailable_reason"] and "None" not in v["unavailable_reason"]


def test_an_out_of_date_quote_is_not_priced_as_live(yahoo):
    """The fallback quote is an old close."""
    yahoo["RELIANCE.NS"]["quote"] = {"regularMarketPrice": 1235.0, "currency": "USD", "stale": True}
    v = fundamentals.get_fundamentals("RELIANCE.NS")["valuation"]
    assert _no_ratios(v) and "live price" in v["unavailable_reason"]
    assert v["price"] is None and v["currency"] is None and v["fx_rate"] is None


def test_years_reported_in_an_older_currency_are_left_out(yahoo):
    """Growth across a change of reporting currency would divide rupees by dollars."""
    for name in ("annualNetIncome", "annualOperatingRevenue"):
        series(yahoo["INFY.NS"], name)[name][0]["currencyCode"] = "INR"
    out = fundamentals.get_fundamentals("INFY.NS")
    assert [y["fiscal_year"] for y in out["years"]] == ["2024", "2025", "2026"]


def test_quarters_in_another_currency_are_not_summed_with_annual_shares(yahoo):
    for p in series(yahoo["INFY.NS"], "quarterlyNetIncome")["quarterlyNetIncome"]:
        p["currencyCode"] = "INR"
    assert fundamentals.get_fundamentals("INFY.NS")["valuation"]["eps_basis"] == "FY2026"


# ------------------------------------------------------- the sentences shown ---

def _reads_well(text):
    """The house style for text a person reads, with the short forms spelled out."""
    assert not re.search(r"[—;:!]|\b(?:CFO|PAT|FCF|EBIT|ROE|capex|pp)\b|/yr|\bplease\b", text), text
    assert ai_guard.advice_in(text) is None, text


def _years(**series):
    """Fiscal years holding only the figures a rule reads."""
    blank = dict.fromkeys(("cash_conversion", "receivables", "revenue", "debt_to_equity", "interest_coverage",
                           "fcf", "shares", "net_margin", "roe"))
    count = max(len(v) for v in series.values())
    return [{**blank, "fiscal_year": str(2024 + i), **{k: v[i] for k, v in series.items()}} for i in range(count)]


@pytest.mark.parametrize("series, side, says", [
    (dict(cash_conversion=[0.5, 0.5, 0.5]), "red", "0.50 times net profit"),
    (dict(cash_conversion=[1.1, 1.1, 1.1]), "green", "1.10 times net profit"),
    (dict(receivables=[100, 150, 225], revenue=[100, 110, 121]), "red", "grew 50% a year and revenue grew 10% a year"),
    (dict(debt_to_equity=[2.5]), "red", "2.50 times shareholders' equity"),
    (dict(debt_to_equity=[0.9, 1.0, 1.3]), "red", "from 0.90 to 1.30 times shareholders' equity over 2 years"),
    (dict(debt_to_equity=[0.2]), "green", "0.20 times shareholders' equity"),
    (dict(debt_to_equity=[1.2, 1.0, 0.8]), "green", "from 1.20 to 0.80 times shareholders' equity over 2 years"),
    (dict(interest_coverage=[1.5]), "red", "1.5 times"),
    (dict(interest_coverage=[3.0]), "red", "3.0 times"),
    (dict(fcf=[-1, -1, 1]), "red", "negative in 2 of the last 3 years"),
    (dict(fcf=[1, 2, 3]), "green", "positive in each of the last 3 years"),
    (dict(shares=[100, 105, 110.25]), "red", "grew 5.0% a year"),
    (dict(shares=[100, 95, 90.25]), "green", "fell 5.0% a year"),
    (dict(net_margin=[0.20, 0.18, 0.15]), "red", "from 20.0% to 15.0% over 2 years"),
    (dict(net_margin=[0.10, 0.12, 0.15]), "green", "from 10.0% to 15.0% over 2 years"),
    (dict(roe=[0.05]), "red", "5.0%"),
    (dict(roe=[0.20, 0.19, 0.18]), "green", "18.0%"),
    (dict(roe=[0.30, 0.25, 0.20]), "red", "from 30.0% to 20.0% over 2 years"),
])
def test_a_flag_says_what_the_figures_show(series, side, says):
    red, green = fundamentals._flags(_years(**series), {})
    shown = red if side == "red" else green
    assert [f for f in shown if says in f["detail"]], shown
    for flag in red + green:
        _reads_well(flag["title"])
        _reads_well(flag["detail"])


@pytest.mark.parametrize("price, says", [
    (3000.0, "above its own"),  # its own average is about 24
    (1600.0, "above its own"),
    (1400.0, "close to its own"),
    (700.0, "below its own"),
])
def test_the_pe_sentence_compares_it_with_its_own_history(yahoo, price, says):
    yahoo["RELIANCE.NS"]["quote"]["regularMarketPrice"] = price
    v = fundamentals.get_fundamentals("RELIANCE.NS")["valuation"]
    assert says in v["verdict"], (v["verdict"], v["premium_to_own_history_pct"])
    _reads_well(v["verdict"])


def test_no_history_is_said_plainly(yahoo):
    yahoo["RELIANCE.NS"]["closes"] = {}
    _reads_well(fundamentals.get_fundamentals("RELIANCE.NS")["valuation"]["verdict"])


def test_what_the_check_leaves_out_reads_as_one_list(yahoo):
    for item in fundamentals.get_fundamentals("AAPL")["not_covered"]:
        _reads_well(item)
        assert item[0].islower() and "/" not in item, item  # the page joins them into one sentence
