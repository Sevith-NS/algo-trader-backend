"""What a symbol is: its company's name, kind, sector and industry. The answers in YAHOO are
real ones, saved on 24 December 2026, and the names in LISTED are as our own list has them.
Only the call to Yahoo and the loading of that list are replaced."""
import threading
import time
from concurrent.futures import ThreadPoolExecutor

import pytest
import requests

import company_lookup
import data_source
import nse_segments
from conftest import auth
from test_market_client import DAY, _age_cache

YAHOO = {  # longname, shortname, quoteType, sector, industry
    "AAPL": ("Apple Inc.", "Apple Inc.", "EQUITY", "Technology", "Consumer Electronics"),
    "BRK-B": ("Berkshire Hathaway Inc.", "Berkshire Hathaway Inc. New", "EQUITY", "Financial Services",
              "Insurance—Diversified"),
    "TSM": ("Taiwan Semiconductor Manufacturing Company Limited", "Taiwan Semiconductor Manufactur", "EQUITY",
            "Technology", "Semiconductors"),
    "HDFCBANK.NS": ("HDFC Bank Limited", "HDFC BANK LTD", "EQUITY", "Financial Services", "Banks—Regional"),
    "SPY": ("State Street SPDR S&P 500 ETF Trust", "State Street SPDR S&P 500 ETF T", "ETF", None, None),
    "BTC-USD": ("Bitcoin USD", "Bitcoin USD", "CRYPTOCURRENCY", None, None),
}
LISTED = {
    "HDFCBANK": ("HDFC Bank", "Financial Services"), "PNB": ("PNB", "Financial Services"),
    "TMB": ("Tamilnad Mercantile", "Financial Services"), "EQUITASBNK": ("Equitas Small Fin", "Financial Services"),
    "BAJFINANCE": ("Bajaj Finance", "Financial Services"), "FEDFINA": ("Fedbank Fin.l Serv.", "Financial Services"),
    "RELIANCE": ("Reliance Industries", "Oil Gas & Consumable Fuels"),
    "URBANCO": ("Urban Company", "Consumer Services"),
    "DHANBANK": ("Dhanlaxmi Bank", "Unclassified"), "FINOPB": ("Fino Payments Bk", "Unclassified"),
    "EPIGRAL": ("Epigral Ltd", "Unclassified"), "BANKA": ("Banka BioLoo", "Unclassified"),
}
HDFC_BANK = {"name": "HDFC Bank", "kind": "EQUITY", "sector": "Financial Services", "industry": "Banks"}


class Search:
    """Yahoo's search. It has other things to offer too, and puts them ahead of the symbol asked
    for. Symbols in `slow` wait for `gate`, `junk` holds answers that aren't one, and `most` is
    how many were ever under way at once."""

    def __init__(self):
        self.known, self.asked, self.down, self.junk = dict(YAHOO), [], False, {}
        self.slow, self.gate, self.takes = set(), threading.Event(), 0.0
        self.running = self.most = 0
        self._lock = threading.Lock()

    def get(self, url, params=None, timeout=15, headers=None):
        assert url == "https://query1.finance.yahoo.com/v1/finance/search"
        symbol = params["q"]
        with self._lock:
            self.asked.append(symbol)
            self.running += 1
            self.most = max(self.most, self.running)
        try:
            time.sleep(self.takes)
            if symbol in self.slow:
                self.gate.wait(10)
            if self.down:
                raise requests.ConnectionError("down")
            fields = ("longname", "shortname", "quoteType", "sector", "industry")
            own = [{"symbol": symbol.lower(), **{k: v for k, v in zip(fields, self.known[symbol]) if v}}
                   ] if symbol in self.known else []
            other = {"symbol": f"{symbol}.MX", "longname": "Somebody Else", "quoteType": "EQUITY", "sector": "Energy"}
            private = {"name": "Somebody Private", "permalink": "somebody", "isYahooFinance": False}
            resp = requests.Response()
            resp.status_code = 200
            resp.json = lambda: self.junk.get(symbol, {"quotes": [private, other, *own], "news": []})
            return resp
        finally:
            with self._lock:
                self.running -= 1


@pytest.fixture()
def yahoo(monkeypatch):
    search = Search()
    for name, value in {"_mem_cache": {}, "_disk_cache": {}, "_save_disk": lambda snapshot: None, "_noted": {},
                        "_breaker": {"failures": 0, "opened_at": 0.0, "probing": False},
                        "_search_breaker": {"failures": 0, "opened_at": 0.0, "probing": False},
                        "http_get": search.get}.items():
        monkeypatch.setattr(data_source, name, value)
    # Threads of its own, all done by the end, so a slow search never reaches the next test.
    with ThreadPoolExecutor(company_lookup._searches._max_workers) as pool:
        monkeypatch.setattr(company_lookup, "_searches", pool)
        yield search
        search.gate.set()


def _table(listed=None):
    return {"symbols": {s: {"symbol": s, "name": name, "industry": industry, "yahoo": f"{s}.NS"}
                        for s, (name, industry) in (listed or LISTED).items()}}


@pytest.fixture()
def nse(monkeypatch):
    monkeypatch.setattr(nse_segments, "_table", _table())
    monkeypatch.setattr(nse_segments, "_retry_at", float("inf"))


def _until(done):
    """Waits for something that other threads do."""
    give_up = time.monotonic() + 3
    while not done() and time.monotonic() < give_up:
        time.sleep(0.01)


def _ask(client, *symbols):
    r = client.get("/api/companies", params={"symbols": ",".join(symbols)}, headers=auth())
    assert r.status_code == 200, r.text
    body = r.json()
    # Every symbol is in exactly one place, and only a whole answer is kept.
    assert sorted([*body["companies"], *body["missing"]]) == sorted(set(symbols))
    assert r.headers["cache-control"] == ("no-store" if body["missing"] else "private, max-age=86400")
    return body


# ---------------------------------------------------------- NSE's own list ---

def test_indian_companies_come_from_the_list_we_already_have(client, nse, yahoo):
    assert _ask(client, "HDFCBANK.NS", "RELIANCE.NS", "HDFCBANK.BO", "URBANCO.NS") == {"missing": [], "companies": {
        "HDFCBANK.NS": HDFC_BANK, "HDFCBANK.BO": HDFC_BANK,
        "RELIANCE.NS": {"name": "Reliance Industries", "kind": "EQUITY", "sector": "Energy",
                        "industry": "Oil Gas & Consumable Fuels"},
        "URBANCO.NS": {"name": "Urban Company", "kind": "EQUITY", "sector": "Consumer Cyclical",
                       "industry": "Consumer Services"}}}
    assert yahoo.asked == []


@pytest.mark.parametrize("symbol,bank", [
    ("HDFCBANK", True), ("PNB", True), ("TMB", True), ("EQUITASBNK", True), ("DHANBANK", True), ("FINOPB", True),
    ("BAJFINANCE", False), ("FEDFINA", False)])
def test_a_bank_is_one_however_the_list_shortens_its_name(client, nse, yahoo, symbol, bank):
    company = _ask(client, f"{symbol}.NS")["companies"][f"{symbol}.NS"]
    assert company["sector"] == "Financial Services" and company["industry"].startswith("Banks") is bank
    assert yahoo.asked == []


def test_the_names_are_as_short_before_growws_arrive(client, yahoo, monkeypatch):
    """Groww's file takes longer than anybody waits, and until then the list has NSE's legal names."""
    monkeypatch.setattr(nse_segments, "_retry_at", float("inf"))
    monkeypatch.setattr(nse_segments, "_table", _table({
        "HDFCBANK": ("HDFC Bank Ltd", "Financial Services"), "URBANCO": ("Urban Company Ltd", "Consumer Services"),
        "PNB": ("Punjab National Bank", "Financial Services")}))
    found = _ask(client, "HDFCBANK.NS", "URBANCO.NS", "PNB.NS")["companies"]
    assert [c["name"] for c in found.values()] == ["HDFC Bank", "Urban Company", "Punjab National Bank"]
    assert found["PNB.NS"]["industry"] == "Banks"


def test_every_industry_nse_uses_has_one_of_yahoos_sectors():
    assert set(company_lookup._SECTOR_OF_INDUSTRY) == {
        "Automobile and Auto Components", "Capital Goods", "Chemicals", "Construction", "Construction Materials",
        "Consumer Durables", "Consumer Services", "Diversified", "Fast Moving Consumer Goods", "Financial Services",
        "Forest Materials", "Healthcare", "Information Technology", "Media Entertainment & Publication",
        "Metals & Mining", "Oil Gas & Consumable Fuels", "Power", "Realty", "Services", "Telecommunication", "Textiles",
        "Utilities"}
    assert set(company_lookup._SECTOR_OF_INDUSTRY.values()) == {
        "Financial Services", "Technology", "Healthcare", "Energy", "Consumer Cyclical", "Consumer Defensive",
        "Communication Services", "Industrials", "Basic Materials", "Utilities", "Real Estate"}


def test_a_listed_company_without_an_industry_gets_it_from_yahoo(client, nse, yahoo):
    """Two thirds of NSE's companies are in none of its indices, and the list has only their names."""
    yahoo.down = True
    assert _ask(client, "EPIGRAL.NS", "BANKA.BO")["missing"] == ["EPIGRAL.NS", "BANKA.BO"]
    yahoo.down = False
    yahoo.known["EPIGRAL.NS"] = ("Meghmani Finechem Limited", "MEGHMANI FINECHEM", "EQUITY", "Basic Materials",
                                 "Specialty Chemicals")  # its old name, and the list has the new one
    assert _ask(client, "EPIGRAL.NS", "BANKA.BO")["companies"] == {
        "EPIGRAL.NS": {"name": "Epigral", "kind": "EQUITY", "sector": "Basic Materials",
                       "industry": "Specialty Chemicals"},
        # Yahoo doesn't have this one, and asking again wouldn't change what we know.
        "BANKA.BO": {"name": "Banka BioLoo", "kind": "EQUITY", "sector": None, "industry": None}}


# ---------------------------------------------------------- Yahoo's search ---

def test_everything_else_is_looked_up_once(client, nse, yahoo):
    yahoo.known["AMD"] = ("Advanced Micro Devices, Inc.", "Advanced Micro Devices, Inc.", "EQUITY", "Technology",
                          "Semiconductors")
    symbols = ["AAPL", "AMD", "BRK-B", "TSM", "SPY", "BTC-USD"]
    found = _ask(client, *symbols)
    assert found["companies"] == {
        "AAPL": {"name": "Apple", "kind": "EQUITY", "sector": "Technology", "industry": "Consumer Electronics"},
        # The screener's own list calls these two AMD and Bitcoin.
        "AMD": {"name": "AMD", "kind": "EQUITY", "sector": "Technology", "industry": "Semiconductors"},
        "BTC-USD": {"name": "Bitcoin", "kind": "CRYPTOCURRENCY", "sector": None, "industry": None},
        "BRK-B": {"name": "Berkshire Hathaway", "kind": "EQUITY", "sector": "Financial Services",
                  "industry": "Insurance—Diversified"},
        "TSM": {"name": "Taiwan Semiconductor Manufacturing", "kind": "EQUITY", "sector": "Technology",
                "industry": "Semiconductors"},
        "SPY": {"name": "State Street SPDR S&P 500 ETF Trust", "kind": "ETF", "sector": None, "industry": None}}
    _age_cache(6 * DAY)
    assert _ask(client, *symbols) == found
    assert sorted(yahoo.asked) == sorted(symbols)


def test_an_indian_fund_is_a_fund_though_yahoo_calls_it_a_share(client, nse, yahoo):
    yahoo.known |= {"NIFTYBEES.NS": ("Nippon India ETF Nifty 50 BeES", None, "EQUITY", None, None),
                    "NFLX": ("Netflix, Inc.", None, "EQUITY", None, None)}
    companies = _ask(client, "NIFTYBEES.NS", "NFLX")["companies"]
    assert {s: c["kind"] for s, c in companies.items()} == {"NIFTYBEES.NS": "ETF", "NFLX": "EQUITY"}


def test_a_sector_yahoo_invents_is_no_sector(client, nse, yahoo):
    """The page groups by the eleven names, so another one would be a group of its own."""
    yahoo.known["ODD"] = ("Odd Inc.", "Odd Inc.", "EQUITY", "Conglomerates", "Conglomerates")
    assert _ask(client, "ODD")["companies"]["ODD"]["sector"] is None


@pytest.mark.parametrize("name,short", [
    ("HDFC Bank Limited", "HDFC Bank"), ("Apple Inc.", "Apple"), ("The Coca-Cola Company", "Coca-Cola"),
    ("Eli Lilly and Company", "Eli Lilly"),
    ("Taiwan Semiconductor Manufacturing Company Limited", "Taiwan Semiconductor Manufacturing"),
    ("Meta Platforms, Inc.", "Meta Platforms"), ("Merck & Co., Inc.", "Merck"),
    ("JPMorgan Chase & Co.", "JPMorgan Chase"), ("Carnival Corporation & plc", "Carnival"),
    # Nothing at the end of these is a legal form.
    ("Hindustan Zinc", "Hindustan Zinc"), ("Rocket Companies", "Rocket Companies"),
    ("Johnson & Johnson", "Johnson & Johnson"), ("HDFC BANK LTD.                R", "HDFC BANK LTD. R"),
    # Never down to nothing.
    ("Limited", "Limited"), ("The Company", "Company"), ("The", "The"), (", Inc.", ", Inc."), ("Inc. Co. Ltd.", "Inc."),
])
def test_a_yahoo_name_loses_its_legal_form(name, short):
    assert company_lookup._tidy(name) == short


def test_a_symbol_yahoo_does_not_have_is_asked_about_once_a_day(client, nse, yahoo):
    assert _ask(client, "AAPL", "ABC.NS")["missing"] == ["ABC.NS"]
    _age_cache(DAY - 60)
    assert _ask(client, "ABC.NS")["missing"] == ["ABC.NS"] and yahoo.asked.count("ABC.NS") == 1
    _age_cache(120)
    yahoo.known["ABC.NS"], yahoo.down = ("Abc Limited", "ABC", "EQUITY", "Energy", "Oil & Gas"), True  # it lists
    assert _ask(client, "ABC.NS")["missing"] == ["ABC.NS"]
    yahoo.down = False
    assert _ask(client, "ABC.NS")["companies"]["ABC.NS"]["name"] == "Abc"


def test_an_empty_answer_is_asked_about_again_after_ten_minutes(client, nse, yahoo):
    """Now and then Yahoo finds nothing at all for a company it has. It did for Coca-Cola."""
    yahoo.junk = {"AAPL": {"quotes": [], "news": []}}
    assert _ask(client, "AAPL")["missing"] == ["AAPL"]
    yahoo.junk = {}
    _age_cache(9 * 60)
    assert _ask(client, "AAPL")["missing"] == ["AAPL"] and yahoo.asked.count("AAPL") == 1
    _age_cache(120)
    assert _ask(client, "AAPL")["companies"]["AAPL"]["name"] == "Apple"


def test_an_outage_is_not_taken_for_an_unknown_symbol(client, nse, yahoo):
    yahoo.down = True
    assert _ask(client, "AAPL", "HDFCBANK.NS") == {"companies": {"HDFCBANK.NS": HDFC_BANK}, "missing": ["AAPL"]}
    yahoo.down = False
    assert _ask(client, "AAPL", "HDFCBANK.NS")["missing"] == []


@pytest.mark.parametrize("junk", [
    "Too Many Requests", [1], {}, {"quotes": None}, {"quotes": "abc"},
    {"finance": {"result": None, "error": {"code": "internal-error", "description": "x"}}},  # an error with a 200
])
def test_an_answer_nobody_can_read_is_no_answer(client, nse, yahoo, caplog, junk):
    """It isn't Yahoo's no either, and it takes nothing from the companies next to it."""
    yahoo.junk = {"AAPL": junk}
    for _ in range(2):
        assert _ask(client, "AAPL", "TSM", "HDFCBANK.NS")["missing"] == ["AAPL"]
    assert yahoo.asked.count("AAPL") == 1 and "Yahoo search failed" in caplog.text and "AAPL" not in caplog.text
    yahoo.junk = {}
    _age_cache(61)
    assert _ask(client, "AAPL", "TSM", "HDFCBANK.NS")["missing"] == []


def test_what_cannot_be_read_in_an_answer_is_left_out(client, nse, yahoo):
    yahoo.junk = {"ODD": {"quotes": [None, 5, {"symbol": 5}, {
        "symbol": "ODD", "longname": 5, "shortname": "Odd Inc.", "quoteType": "EQUITY", "sector": ["Energy"],
        "industry": {}}]}, "BLANK": {"quotes": [{"symbol": "BLANK", "longname": "  ", "quoteType": "EQUITY"}]}}
    nothing = {"kind": "EQUITY", "sector": None, "industry": None}
    assert _ask(client, "ODD", "BLANK")["companies"] == {"ODD": {"name": "Odd", **nothing},
                                                         "BLANK": {"name": "BLANK", **nothing}}


def test_the_deep_dives_profile_is_kept_apart(client, nse, yahoo, monkeypatch):
    """That one is cached by symbol too. Under one key, each would read the other's entry as its own."""
    class Ticker:
        def __init__(self, symbol):
            self.info, self.calendar = {"industry": "Consumer Electronics"}, {}
    monkeypatch.setattr(data_source.yf, "Ticker", Ticker)
    monkeypatch.setattr(data_source, "_MIN_CALL_SPACING", 0)
    _ask(client, "AAPL")
    assert data_source.get_company_profile("AAPL")["industry"] == "Consumer Electronics"
    assert data_source.get_company_profile("TSM") and _ask(client, "TSM")["companies"]["TSM"]["sector"] == "Technology"


# ------------------------------------------------------------- never a wait ---

def test_four_searches_at_a_time_for_everybody_together(nse, yahoo):
    """Yahoo counts the calls from our address, not from one person."""
    yahoo.takes = 0.03
    with ThreadPoolExecutor(3) as people:
        list(people.map(lambda who: company_lookup.get_companies([f"{who}{i}" for i in range(6)]), "XYZ"))
    assert len(yahoo.asked) == 18 and yahoo.most == 4


def test_a_slow_answer_is_left_for_the_next_request(client, nse, yahoo, monkeypatch):
    assert company_lookup._WAIT == 5
    monkeypatch.setattr(company_lookup, "_WAIT", 0.5)
    yahoo.slow = {"TSM"}
    started = time.monotonic()
    body = _ask(client, "TSM", "AAPL")
    assert time.monotonic() - started < 1.5
    assert body["missing"] == ["TSM"] and list(body["companies"]) == ["AAPL"]
    yahoo.gate.set()  # it went on behind the answer
    assert _ask(client, "TSM", "AAPL")["missing"] == [] and yahoo.asked.count("TSM") == 1


def test_searches_nobody_waits_for_any_more_are_dropped(nse, yahoo, monkeypatch):
    """Otherwise every page that asks again adds its whole list to the queue."""
    monkeypatch.setattr(company_lookup, "_WAIT", 0.2)
    symbols = [f"S{i}" for i in range(20)]
    yahoo.slow = set(symbols)
    assert company_lookup.get_companies(symbols)["missing"] == symbols
    yahoo.gate.set()
    time.sleep(0.2)
    assert len(yahoo.asked) == 4


def test_a_search_that_hangs_costs_nobody_their_other_companies(nse, yahoo, monkeypatch):
    """Several people hold the same stock. With a search each, they fill all four threads with it."""
    monkeypatch.setattr(company_lookup, "_WAIT", 0.5)
    yahoo.known |= {f"OWN{i}": YAHOO["TSM"] for i in range(6)}
    yahoo.slow = {"AAPL"}
    with ThreadPoolExecutor(6) as people:
        answers = list(people.map(lambda i: company_lookup.get_companies(["AAPL", f"OWN{i}"]), range(6)))
    assert [a["missing"] for a in answers] == [["AAPL"]] * 6 and yahoo.asked.count("AAPL") == 1


@pytest.mark.parametrize("waits", [(0.4, 2.0), (2.0, 0.4)])
def test_a_search_goes_on_for_whoever_still_waits(nse, yahoo, monkeypatch, waits):
    """Two people share it. The last to ask can be the first to stop, when NSE's list took most of the time."""
    yahoo.slow, asks = {f"S{i}" for i in range(4)}, {}
    with ThreadPoolExecutor(3) as people:
        people.submit(company_lookup.get_companies, sorted(yahoo.slow))
        _until(lambda: yahoo.running == 4)  # nothing else starts before the gate opens
        for seconds in waits:
            monkeypatch.setattr(company_lookup, "_WAIT", seconds)
            asks[seconds] = people.submit(company_lookup.get_companies, ["AAPL"])
            time.sleep(0.1)
        assert asks[0.4].result()["missing"] == ["AAPL"]
        yahoo.gate.set()
        assert asks[2.0].result()["missing"] == []
    assert yahoo.asked.count("AAPL") == 1


def test_pages_that_give_up_at_the_same_moment_do_not_trip_over_each_other(nse, yahoo, monkeypatch):
    """They share every search, and each of them wants to drop the ones that haven't started."""
    monkeypatch.setattr(company_lookup, "_WAIT", 0.1)
    yahoo.slow = {f"S{i}" for i in range(4)}
    company_lookup.get_companies(sorted(yahoo.slow))  # from here on nothing else starts
    with ThreadPoolExecutor(8) as pages:
        for turn in range(5):
            symbols = [f"NEW{turn}X{i}" for i in range(20)]
            answers = pages.map(company_lookup.get_companies, [symbols] * 8)
            assert [a["missing"] for a in answers] == [symbols] * 8


def test_a_long_list_that_is_asked_for_again_queues_behind_the_others(nse, yahoo, monkeypatch):
    """A page asks again for what it didn't get. If that kept its place, everybody would wait for all of it."""
    monkeypatch.setattr(company_lookup, "_WAIT", 1.0)
    yahoo.slow, long = {f"S{i}" for i in range(4)}, [f"LONG{i}" for i in range(20)]
    with ThreadPoolExecutor(4) as people:
        people.submit(company_lookup.get_companies, sorted(yahoo.slow))
        _until(lambda: yahoo.running == 4)
        page = people.submit(company_lookup.get_companies, long)
        time.sleep(0.5)
        people.submit(company_lookup.get_companies, ["TSM"])
        page.result()
        people.submit(company_lookup.get_companies, long)
        time.sleep(0.1)
        yahoo.gate.set()
    assert yahoo.asked.index("TSM") < 8  # with the first four that come after the slow ones


def test_a_burst_of_slow_lists_leaves_threads_for_the_other_routes(client, nse, yahoo):
    """All routes share 40 threads. Whoever can't wait gets what is known at once, and starts no searches."""
    yahoo.known["SLOW"], yahoo.slow, new = YAHOO["TSM"], {"SLOW"}, [f"NEW{i}" for i in range(50)]
    with ThreadPoolExecutor(45) as burst:
        answers = [burst.submit(_ask, client, "SLOW", "HDFCBANK.NS") for _ in range(45)]
        _until(lambda: sum(a.done() for a in answers) == 37)
        asked = time.monotonic()
        assert client.get("/api/health").status_code == 200 and time.monotonic() - asked < 1
        assert _ask(client, *new)["missing"] == new and yahoo.asked == ["SLOW"]
        yahoo.gate.set()
    assert sorted(len(a.result()["missing"]) for a in answers) == [0] * 8 + [1] * 37
    assert all(a.result()["companies"]["HDFCBANK.NS"] == HDFC_BANK for a in answers)
    assert _ask(client, "TSM")["missing"] == []  # and then there is room to wait again


def test_a_known_company_does_not_queue_behind_a_slow_search(nse, yahoo):
    company_lookup.get_companies(["AAPL"])
    yahoo.slow = {f"S{i}" for i in range(4)}
    with ThreadPoolExecutor(1) as somebody:
        somebody.submit(company_lookup.get_companies, sorted(yahoo.slow))
        _until(lambda: yahoo.running == 4)
        started = time.monotonic()
        assert company_lookup.get_companies(["AAPL"])["missing"] == []
        assert time.monotonic() - started < 0.5
        yahoo.gate.set()


def test_a_slow_nse_list_holds_up_neither_the_answer_nor_yahoo(client, yahoo, monkeypatch):
    loaded = threading.Event()
    monkeypatch.setattr(nse_segments, "_table", None)
    monkeypatch.setattr(nse_segments, "get_table", lambda: loaded.wait(3) and _table())
    monkeypatch.setattr(company_lookup, "_WAIT", 0.5)
    yahoo.takes = 0.1  # so it has to start before the list has used up the time
    started = time.monotonic()
    body = _ask(client, "HDFCBANK.NS", "AAPL")
    assert time.monotonic() - started < 1.5
    assert body["missing"] == ["HDFCBANK.NS"] and list(body["companies"]) == ["AAPL"]
    loaded.set()
    assert _ask(client, "HDFCBANK.NS", "AAPL")["companies"]["HDFCBANK.NS"] == HDFC_BANK
    assert yahoo.asked == ["AAPL"]  # late is not the same as out of reach


def test_a_slow_list_and_a_slow_search_share_the_same_five_seconds(client, yahoo, monkeypatch):
    monkeypatch.setattr(nse_segments, "_table", None)
    monkeypatch.setattr(nse_segments, "get_table", lambda: time.sleep(0.8) or _table())
    monkeypatch.setattr(company_lookup, "_WAIT", 1.0)
    yahoo.slow = {"AAPL"}
    started = time.monotonic()
    assert _ask(client, "AAPL", "HDFCBANK.NS") == {"companies": {"HDFCBANK.NS": HDFC_BANK}, "missing": ["AAPL"]}
    assert time.monotonic() - started < 1.6


def test_a_list_that_is_loaded_again_is_not_waited_for(client, nse, yahoo, monkeypatch):
    """That happens every ten minutes for as long as a part of it is missing."""
    loaded = threading.Event()
    monkeypatch.setattr(nse_segments, "get_table", lambda: loaded.wait(3))
    monkeypatch.setattr(company_lookup, "_WAIT", 1.0)
    started = time.monotonic()
    assert _ask(client, "HDFCBANK.NS", "TSM", "SPY.NS") == {"companies": {
        "HDFCBANK.NS": HDFC_BANK, "TSM": {"name": "Taiwan Semiconductor Manufacturing", "kind": "EQUITY",
                                          "sector": "Technology", "industry": "Semiconductors"}},
        "missing": ["SPY.NS"]}
    assert time.monotonic() - started < 0.5 and sorted(yahoo.asked) == ["SPY.NS", "TSM"]
    loaded.set()


def test_growws_slow_file_does_not_hide_what_nse_has_sent(client, yahoo, monkeypatch):
    """It is 20 MB, and a server that has just started has no list from before."""
    groww = threading.Event()

    def get(url, params=None, timeout=15, headers=None):
        if url == nse_segments._GROWW_INSTRUMENTS_URL:
            groww.wait(5)
            raise requests.ReadTimeout("hang")
        assert "nsearchives" in url, url
        resp = requests.Response()
        resp.status_code, resp._content = 200, (b"Company Name,Industry,Symbol,Series,ISIN Code\n"
                                                b"HDFC Bank Ltd.,Financial Services,HDFCBANK,EQ,INE040A01034\n")
        return resp
    for name, value in {"_table": None, "_instruments": None, "_retry_at": 0.0, "_asked": {},
                        "_SNAPSHOT_FILE": "/nonexistent/x", "_INSTRUMENTS_FILE": "/nonexistent/x"}.items():
        monkeypatch.setattr(nse_segments, name, value)
    monkeypatch.setattr(data_source, "http_get", get)
    monkeypatch.setattr(company_lookup, "_WAIT", 0.5)
    try:
        # The other one may be on Groww's, so that isn't a question for Yahoo yet.
        assert _ask(client, "HDFCBANK.NS", "EPIGRAL.NS") == {
            "companies": {"HDFCBANK.NS": HDFC_BANK}, "missing": ["EPIGRAL.NS"]}
    finally:
        groww.set()
        company_lookup._nse.submit(int).result(10)  # the list is in place before the next test begins


def test_yahoo_answers_for_india_when_nse_is_out_of_reach(client, yahoo, monkeypatch):
    def down():
        raise nse_segments.SegmentsUnavailableError("x")
    monkeypatch.setattr(nse_segments, "_table", None)
    monkeypatch.setattr(nse_segments, "get_table", down)
    assert _ask(client, "HDFCBANK.NS")["companies"] == {"HDFCBANK.NS": {**HDFC_BANK, "industry": "Banks—Regional"}}


def test_a_us_portfolio_never_asks_nse(client, yahoo, monkeypatch):
    asked = []
    monkeypatch.setattr(nse_segments, "get_table", lambda: asked.append(1) or _table())
    _ask(client, "AAPL", "SPY")
    assert asked == []


# --------------------------------------------------------------- the route ---

def test_the_symbols_follow_the_rules_of_the_quotes_route(client, nse, yahoo):
    too_many = ",".join(f"S{i}" for i in range(251))
    for route in ("quotes", "companies"):
        for symbols in (too_many, "AAPL,a b", ","):
            r = client.get(f"/api/{route}", params={"symbols": symbols}, headers=auth())
            assert (r.status_code, r.json()["error"]) == (400, "Send 1 to 250 symbols, separated by commas.")
        assert client.get(f"/api/{route}?symbols=AAPL").status_code == 401
    r = client.get("/api/companies?symbols=hdfcbank.ns,,HDFCBANK.NS, reliance.ns", headers=auth())
    assert list(r.json()["companies"]) == ["HDFCBANK.NS", "RELIANCE.NS"] and yahoo.asked == []
