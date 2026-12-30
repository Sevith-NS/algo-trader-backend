# Polaris API reference

What each backend endpoint does, who can call it, and which outside services sit behind it.
The source of truth is the code in `flint_api/routers/`. This file was last checked against it on 2026-12-24.

Institutions, the paid part of Polaris, isn't in this project, so its routes aren't in this file. The API works without them.

## How a request reaches the API

```
Browser ──> Next.js BFF  /api/backend/api/<route>   (frontend/src/app/api/backend/[...path]/route.ts)
              │  swaps the Clerk session cookie for a short-lived Clerk token
              │  refuses cross-site writes (CSRF check)
              │  forwards pb_* broker cookies in X-Broker-Sessions
              │  gives up after 45 s (504 `timeout`), except on the slow routes:
              │  chat, desk, backtests, deep dive, risk report, holdings intel
              ▼
FastAPI  http://127.0.0.1:5000/api/<route>   (flint_api/main.py)
```

- **Auth:** every route needs a valid Clerk token (`Authorization: Bearer …`) except `GET /api/health`, `GET /api/health/ready` and `GET /api/public/landing`. The browser never calls the API directly.
- **Errors:** always flat JSON, `{error, code, ref?, fields?}`. `error` is a sentence for the user. `ref` is on every 5xx and is the request id in the logs.
- **When something is down:** a database, Yahoo, news or Clerk outage is a 503 with code `unavailable`. The database's also has `Retry-After`. A 500 means a bug. A number that couldn't be read is `null`, never 0 and never an old value passed off as new.
- **Rate limits** are per user, by scope (`flint_api/ratelimit.py`):

| Scope | Burst | Refill | Used for |
|---|---|---|---|
| `standard` | 120 | 1 / s | cached market data, reads |
| `expensive` | 12 | 1 / 10 s | fan-out work, single LLM calls |
| `agents` | 3 | 1 / min | AI desk runs (7 model calls each, and up to 14 when answers have to be asked for again) |
| `write` | 60 | 1 / 2 s | anything that changes user data |
| `backtest` | 6 | 1 / 30 s | backtests and sweeps |

Buckets live in one server process. The daily AI allowance is counted in Postgres, so it holds across all of them (`flint_api/usage.py`, days in India time):

| Allowance | A user, each day |
|---|---|
| Ask Polaris chats | 40 |
| Research desk runs | 5 |
| Deep dives written | 10 |
| Everyone together | `AI_DAILY_TOTAL`, 600 unless set. 0 switches AI off. |

Opening a run or a write-up that's already saved costs nothing. Past the limit, chat answers 429, and the desk and deep dive send the same sentence in their own answer.

- **Status:** 201 for a new order, alert, watchlist, watchlist item or broker connection. 204 for deleting any of those or a chat, and for marking firings as seen. Everything else is 200.
- **Streams:** routes marked SSE stream `text/event-stream` events. A stream that ends without `done` or `error` was cut off.
- **Cache:** the cache column is the `Cache-Control` max-age the API sets.

---

## Service

| Method | Path | What it does |
|---|---|---|
| GET | `/api/health` | Is the process up? No auth. |
| GET | `/api/health/ready` | Can signed-in requests work? Asks the database for the newest migration, within 2 seconds, and answers 503 if it can't. No auth. For an uptime monitor. |
| GET | `/api/session` | Echoes the verified Clerk identity, so the frontend can confirm the token path works. |

## Public (`public.py`)

| Method | Path | What it does |
|---|---|---|
| GET | `/api/public/landing` | **No auth.** Headline indices for India and the US (with breadth) plus USD/INR, each with source and time, and today's price and move of 12 fixed large companies, for the landing page. Built at most once a minute per process with 3 Yahoo calls, and every caller gets the same copy, so traffic can't amplify upstream calls. Vercel's CDN keeps the last whole answer for a day and hands it out while it asks for a new one. A part that fails keeps its last figures and their times, and `companies` fails when fewer than 6 of the 12 have a price. Each company has `stale`, true when its price couldn't be refreshed. An answer with a part missing is kept for a minute only, and one with nothing in it is a 503. The Next.js server fetches it (`publicGet` in `frontend/src/lib/server-api.ts`, revalidated every 60 s); the browser never does. |

## Me: profile and account (`me.py`)

| Method | Path | What it does |
|---|---|---|
| GET | `/api/me` | Profile: plan, base currency, `risk_per_trade_pct`, markets, onboarded flag. |
| PATCH | `/api/me` | Update base currency, risk per trade (0–10%), or markets. |
| POST | `/api/me/onboarding` | First-run setup: base currency, markets, risk %, and paper starting cash (creates the paper account). |
| GET | `/api/me/export` | Everything Polaris stores about the user, as one JSON download: profile, paper account, fills, watchlists, desk notes, alerts, chats and daily AI use. |
| DELETE | `/api/me` | Deletes all Polaris data and the Clerk account. The user must type a confirmation. |

## Accounts: paper ledger and real holdings (`ledger.py`)

Paper accounts are rows in Neon. Real accounts are **not** stored: each one is a broker connection held in an encrypted cookie in the user's browser, and its id is the connection id.

| Method | Path | What it does |
|---|---|---|
| GET | `/api/accounts` | Paper accounts from the DB, plus one real account per connected broker in this browser. |
| GET | `/api/accounts/{id}/positions` | Paper only. Replays fills (average cost) into cash, open positions, and value/P&L. Prices for the first 50 positions come in one batch, and rates in another. A price that's missing or old gives `price_unavailable: true` and nulls. |
| GET | `/api/accounts/{id}/fills` | The fill history (append-only). `limit` 1–200. |
| POST | `/api/accounts/{id}/orders` | Paper market order. The server prices it; the client never sends a price. Stale quotes are refused. `client_order_id` makes a retry land once, so send the same id again after a lost reply. When the market is shut the order fills at the last price, and the answer says so: `market_closed` (null when the hours aren't known) and `price_as_of`. Real accounts get a 403. |
| GET | `/api/accounts/{id}/holdings` | Real only. Holdings fetched **live from the broker** on every call, with FX into the base currency and totals. `fx` says which exchange rate was used for each currency in the rows other than the base, as `{"USD": {"rate": "84.92", "as_of": "2026-12-24T06:00:00Z", "source": "Yahoo Finance (delayed)"}}`: units of the base currency for one unit, when it was quoted (null when not known), and where it comes from. `rate` is null when there is none, and then the converted total is null too. `not_shown` names what the broker lists that Polaris can't read (mutual funds, unknown symbols), and `totals.left_out` names holdings without a price. A total with nothing to add up is null. `margin_funded_quantity` is the part bought on margin. A broker session that has ended is a 409 `needs_reconnect`. `expensive`. |
| GET | `/api/accounts/{id}/performance` | Performance (TWR/XIRR against a benchmark) over `period`: `1m`, `3m`, `6m`, `1y`, `ytd` or `all`. 503 when past prices or exchange rates fail to load, never a chart at the price paid. `expensive`. |

## Brokers: read-only connections (`brokers.py`, `brokers/*.py`, `broker_jar.py`)

No endpoint can place a real order. Nothing per broker is configured on the server: each user brings their own broker developer app (Zerodha, Upstox, FYERS, Angel One, Dhan) or a read-only token (Groww, INDmoney, Binance). Tokens and app keys are sealed with AES-GCM into httpOnly `pb_*` cookies bound to the Clerk user, kept for as long as the user chose, and never written to the DB or returned by any route. The server only needs `BROKER_TOKEN_KEY`.

| Method | Path | What it does |
|---|---|---|
| GET | `/api/brokers` | This browser's connections (with `kept_until`, `session_only`), plus each broker's fields, help link and `callback_path`, and `max_keep_days`. Deletes expired or unreadable cookies. |
| GET | `/api/brokers/watchlist` | One read-only list per connection: its holdings and today's positions, live. `expensive`. |
| POST | `/api/brokers/{broker}/connect` | OAuth brokers. Body: `redirect_uri` (must be `<authorized party><callback_path>`) and either `app` (the user's app keys) + `keep` / `keep_until`, or `connection_id` to reconnect with saved keys. Sets a 10-minute `pb_state` cookie and returns the broker's login URL. |
| POST | `/api/brokers/{broker}/session` | Called by the callback page with the broker's one-time values (Zerodha: `request_token`). Checks `pb_state`, exchanges for an access token with the user's app keys, and saves the connection cookie. |
| POST | `/api/brokers/{broker}/link` | Key-based brokers (Groww, INDmoney, Binance). Body: `credentials` + `keep` / `keep_until`. Checks the pasted token or key with the broker, then saves it. |
| DELETE | `/api/brokers/{connection_id}` | Forgets the connection and its keys and ends the broker session where the broker supports it. |

**Broker names:** `zerodha`, `upstox`, `groww`, `angel`, `fyers`, `dhan`, `indmoney`, `binance`.

**Keep (like a GitHub token's expiration):** `session` (browser-session cookie, at most 24 hours), `token` (until the broker session ends), `7d`, `30d`, `90d`, or `custom` with a zoned `keep_until` up to 90 days out. The deadline is inside the sealed cookie and checked on every request.

**Zerodha flow:**
1. The user creates a Kite Connect app at developers.kite.trade with Redirect URL `<frontend>/settings/brokers/callback`, and enters its API key and secret in Settings.
2. `connect` returns the Kite login URL for that app.
3. The user logs in, and Kite redirects to the callback page, which calls `session`.
4. The API calls `api.kite.trade/session/token`, signed with the user's secret.
5. Holdings come from `/portfolio/holdings`; positions from `/portfolio/positions`.

The session ends at 06:00 IST. Reconnecting reuses the saved keys and opens Zerodha's login page again.

## Market data (`market.py`)

| Method | Path | What it does | Cache |
|---|---|---|---|
| GET | `/api/search?q=` | Symbol search (Yahoo). Each query is kept for 10 minutes on the server. 503 when Yahoo is down. | 300 s |
| GET | `/api/quote?symbol=` | One quote. `stale: true` when Yahoo is down and this is the last good one, or when the listing hasn't traded for more than 5 days. `previousClose` and `regularMarketChangePercent` are null when the close before isn't known. | 30 s |
| GET | `/api/quotes?symbols=` | Quotes and a month of daily closes for up to 250 symbols, separated by commas: `{quotes: {symbol: quote}, closes: {symbol: [..]}}`. One Yahoo call for every 20. For lists. | 30 s |
| GET | `/api/companies?symbols=` | The company behind each symbol, for up to 250 symbols separated by commas: `{companies: {symbol: {name, kind, sector, industry}}, missing: [..]}`. `kind` is Yahoo's type, such as EQUITY, ETF or CRYPTOCURRENCY. Yahoo calls India's funds EQUITY, and here they're ETF. `sector` is one of Yahoo's 11 names or null, and a bank's `industry` starts with "Banks". NSE's list answers for the Indian companies it has an industry for. Every other symbol takes one Yahoo search, remembered for a week. The answer waits at most 5 seconds. Only 8 requests wait at once, and any others get what is already known. `missing` has the symbols that weren't ready, so ask for those again, and the ones Yahoo doesn't know, which it's asked about once a day. When Yahoo answers with nothing at all, it's asked again after 10 minutes. Not cached while anything is missing. | 1 day |
| GET | `/api/chart?symbol=&interval=&range=` | OHLCV candles. The range is clamped to what the interval allows; the response says so. `exchange_timezone` is where the exchange is, for the times on intraday bars. | 300 s |
| GET | `/api/trending` | Trending symbols. | 120 s |
| GET | `/api/market-overview` | The day's best and worst of 15 large US stocks. The web app doesn't ask for it any more. 503 when no price loads and there's no earlier answer. | 120 s |
| GET | `/api/markets/pulse?market=in\|us` | Headline indices, breadth and sectors for one market. `as_of` is when each price traded. | 60 s |
| GET | `/api/markets/moves?market=in\|us` | The day's move of every large company in one market, to draw them all at once. `moves` is a list of `[symbol, percent]`, and `biggest` has the 5 largest moves with name and price. India is the NIFTY 500 from the movers scan. The US is the screener's large companies. `partial: true` while prices are still loading, and that answer isn't cached. | 60 s |
| GET | `/api/fx?pair=USDINR` | One FX rate, with its source and time. | 60 s |
| GET | `/api/discover?universe=&all=` | Tagged stocks across a universe (screener engine). `all=true` adds the ones without a tag. | 300 s |
| GET | `/api/screens` | Catalogue of predefined screens. | 10 min |
| GET | `/api/screens/run?id=&universe=` | Runs one screen over a universe. | 300 s |
| GET | `/api/levels?universe=&side=&limit=` | Support and resistance levels across a universe. `limit` 1–200, 40 unless set. | 300 s |
| GET | `/api/movers/scopes` | Available NSE mover scopes (segments). | 10 min |
| GET | `/api/movers?scope=&min_move=&limit=` | Top gainers and losers for a scope. `big_movers` holds at most `limit` rows, and `big_mover_count` counts them all. Not cached while still warming. | 60 s |

Scans that parse nothing, empty lists and error answers are sent `no-store`, so an upstream outage isn't cached.
In `universes[]`, `count` is null while an Indian list hasn't been loaded yet, and `available: false` means NSE couldn't be reached. Polaris waits at most 6 seconds for NSE and remembers a failure for 10 minutes.

**How Yahoo is protected** (`data_source.py`): one call at a time, 1.5 seconds apart, with a queue that refuses at 8 seconds (search and `/api/companies` skip the queue, and at most 4 company searches run at once). Everything is cached, and requests for the same thing share one call. A pulse waits up to 12 seconds for a call that another request made, and the US moves wait up to 6. After that they answer with what is cached. After 5 failures in a row nothing is asked for a minute, and the last good answers are served, marked as old. Searches count their failures apart, so a failing search never stops the prices.

## Per-symbol research (`symbol.py`)

| Method | Path | What it does |
|---|---|---|
| GET | `/api/quant-signals?symbol=` | The quant engine (`quant_models.py`): factor readings, composite score, indicators and solved levels (entry, stop, T1/T2, side, odds). The router strips `signal`, `action`, `conviction` and `position_sizing`; size comes from the user's own risk % in the UI. |
| GET | `/api/ml-insights?symbol=` | Floor pivots (two supports, two resistances) and `fear_greed_index`, the same headline tone from 0 to 100 as the News tab, null without headlines. No machine learning and no forecast (`ml_models.py`). |
| GET | `/api/advanced-signals?symbol=` | ATR and 20-day SMA (`ml_models.py`). BUY/SELL labels and their stop/take-profit are stripped. Not used by the UI. |
| GET | `/api/fundamentals?symbol=` | Five years of statements, health score, red flags, and valuation against the company's own history. Ratios are left out, with the reason, when the statements and the price are in different currencies and no rate is known. `failed: true` means they're missing for now and will be back, and the answer is kept for a minute instead of an hour. |
| GET | `/api/news/ticker?symbol=` | Headlines for a symbol. 503 when every news feed is down, so an outage never reads as a quiet week. |
| GET | `/api/news-intel?symbol=` | Headlines scored for tone and sources. 503 as above. |
| GET | `/api/deep-analysis?symbol=&ai=` | Fundamentals, technical structure and five `readings.pillars` (−1…+1, null if a source is down), with no blended call, conviction or "interesting price". `narrative` is the newest saved AI write-up for the symbol (any user's) and `narrative_at` its IST day. `narrative_sources` lists what it was written from (`profile`, and `news` with title, outlet, published and link), or null for a write-up saved before sources were kept. `ai=true` writes a new one only when none was written today, and returns `narrative: null` with the reason in `narrative_note` if that write fails rather than the older note. One written while a source was down isn't saved for others. Writing stops after 240 seconds. It explains without recommending; only known sections are kept, and sentences with advice or a number that isn't in the data are cut (`ai_guard.py`). `expensive`. |

> **Regulatory note (2026-10-19):** Polaris shows readings, never calls. No buy/sell/hold label, conviction or engine-suggested size leaves these routes or the desk (`tests/test_no_calls.py`, `tests/test_desk_no_calls.py`). `/api/ml-insights` has no price forecast.

## AI (`ai.py`)

| Method | Path | What it does |
|---|---|---|
| POST | `/api/ai-chat` | Ask Polaris. Up to 40 messages (a question up to 4,000 characters), with an optional paper portfolio snapshot (capped at 20 KB) and symbol. `stream: true` answers by SSE with `delta` pieces, then `done` with the chat's `thread_id`, or `error`. Send `thread_id` to continue a saved chat. Advice is cut before it's sent. The numbers in an answer aren't checked. An answer that isn't finished after 240 seconds ends with `error`. `expensive`. |
| POST | `/api/agents/run` | **SSE.** The research desk (`agents_desk.py`). Events: `status` (what it's doing), `context`, 4× `analyst` (readings −1…+1), `debate` (case for strength vs caution), `summary` (balanced, how the plan was computed), `rules` (deterministic sizing from the user's own `risk_per_trade_pct`, no model), `journal`, `done`, and `notice` when a backup model takes over. Without `portfolio.account_currency` the size is worked out in the paper account's currency. No agent outputs a call, conviction, target or size. A note is kept per run. The model's part (analysts, debate, summary) is saved per symbol, round count and IST day in `research_runs` and replayed to the next user without a model call; `context.portfolio`, `rules` and the note are always worked out for the caller, and `context.as_of` is when the data was read. `context.sources` lists the headlines the AI was given, in the shape of `narrative_sources` (`profile` null, `news` up to 10 with title, outlet, published and link). Runs saved before 2026-12-24 have no `sources`. `context.engines` says which data sources answered. Only a run with every source up, every seat filed and nothing cut by the checks is saved, and the run stops with an `error` event when no analyst could file. `context.saved_run` says whether this is a saved run and `context.made_at` when its text was written; the price, plan and rules are always read again. A run ends with an `error` event after 240 seconds. Sentences with advice, or a number that isn't in the data, are cut. `agents` scope. |
| GET | `/api/agents/routing` | Admin only. Where model calls are being routed. |

## Chat history (`chats.py`)

`/api/ai-chat` saves every answered turn. A new chat gets a short title after its first answer.

| Method | Path | What it does |
|---|---|---|
| GET | `/api/chats` | The user's chats, newest first, with their number of messages. `limit` 1–100. |
| GET | `/api/chats/{id}` | One chat with its messages. |
| DELETE | `/api/chats/{id}` | Deletes a chat and its messages for good. |

## Portfolio analytics (`portfolio.py`)

| Method | Path | What it does |
|---|---|---|
| POST | `/api/portfolio-analytics` | Risk analytics over up to 12 positions and a cash balance: VaR, drawdown, concentration and similar. Send `averagePrice` in the listing's own currency, and `fx_rate` for a holding in another currency. 503 when past prices fail to load. `risk.left_out` names holdings with too short a history, `days_used` says how many days were measured, and the index and risk-free rate follow where most of the money is. |
| POST | `/api/portfolio-optimization` | Optimised weights for 2 or more symbols. `expensive`. |
| POST | `/api/holdings-intel` | Per-holding summary: health grade, red flags, valuation vs history, phase, news stance and readings (no calls). `expensive`. |

## Backtesting (`backtest.py`)

| Method | Path | What it does |
|---|---|---|
| GET | `/api/backtest/strategies` | The strategy registry and its parameters. |
| POST | `/api/backtest/run` | One event-driven backtest, with costs and an optional benchmark. |
| POST | `/api/backtest/optimize` | **SSE.** Parameter grid sweep. |
| POST | `/api/backtest/walk-forward` | **SSE.** Walk-forward validation. |

A walk-forward fold where no setting traded in its training window is sent as `skipped` with a `reason`, and isn't in the final `folds`.

Sweeps and walk-forwards stop after 240 seconds and end with what they have. `done` then has `partial: true` with `runs_done` and `runs_total`, and its `verdict` says it ran out of time instead of judging the strategy.

**How trades are filled** (`backtest/engine.py`): at the next bar's open. A stop or target that the price jumps over fills at the open. After a stop or target the strategy stays out until its own signal changes. Days, weeks and months are dated by the exchange's calendar. Intraday times are UTC.

## Watchlists (`watchlists.py`)

| Method | Path | What it does |
|---|---|---|
| GET | `/api/watchlists` | The user's lists and their items. |
| POST | `/api/watchlists` | Create a list. |
| PATCH | `/api/watchlists/{id}` | Rename a list. |
| DELETE | `/api/watchlists/{id}` | Delete a list. |
| POST | `/api/watchlists/{id}/items` | Add a symbol. |
| DELETE | `/api/watchlists/{id}/items/{symbol}` | Remove a symbol. |

## Alerts (`alerts.py`)

Alerts trigger when price crosses above or below a level, or when the day's move passes a percentage. There's no background worker: alerts are checked when the app lists alerts or polls firings, at most once a minute per user, on delayed quotes, with one Yahoo call for every 20 symbols. A stale quote never fires an alert, and each alert fires once until it's re-armed.

| Method | Path | What it does |
|---|---|---|
| GET | `/api/alerts` | List alerts (and run the per-minute check). |
| POST | `/api/alerts` | Create an alert. Maximum 50. |
| PATCH | `/api/alerts/{id}` | Edit the level or note, pause, or re-arm. |
| DELETE | `/api/alerts/{id}` | Delete. |
| GET | `/api/alerts/firings?limit=` | Recent firings (the bell popover), 1–100 and 20 unless set, each with the level that was crossed, even if the alert was edited later. |
| POST | `/api/alerts/firings/seen` | Mark firings as seen. |

## Journal (`journal.py`)

| Method | Path | What it does |
|---|---|---|
| GET | `/api/journal?symbol=&limit=` | The user's desk notes, newest first, 1–200 and 60 unless set: summary, what to watch, analyst readings. Nothing is scored. Older notes keep their legacy fields. |
| DELETE | `/api/journal/{id}` | Can be restored for 30 days, then it's gone for good. |
| POST | `/api/journal/{id}/restore` | Restore a deleted entry. |

## News (`news.py`)

| Method | Path | What it does |
|---|---|---|
| GET | `/api/news` | Global market headlines from Google News, for eight topics. Only http(s) links are kept. 503 when every feed is down. |

---

## Outside services the API calls

| Service | Used for | Notes |
|---|---|---|
| Yahoo Finance (`query1`/`query2.finance.yahoo.com`) | Quotes, charts, search, FX, fundamentals | Unofficial and free. Quotes can be delayed. |
| NSE (`nseindia.com`, `nsearchives.nseindia.com`) | Index constituents, segments, movers universe | Public pages. Mind NSE's terms on redistribution. |
| Google News RSS, Bing News RSS, Yahoo Finance RSS (US stocks) | Headlines | Each feed gets 6 seconds. An outage of all of them is remembered for a minute. |
| Google Gemini | AI chat, desk seats, deep-analysis write-up | Routed through `llm_router.py`. With `OMNIROUTE_PRIMARY=1` the desk, the write-up and AI chat (Ask Polaris) call an OpenAI-compatible server first (e.g. a local Ollama model) and Gemini becomes the fallback. |
| Neon Postgres (`research_runs`) | Saved desk runs and write-ups | Shared by every user, no row-level security: rows hold symbol data only, never user data. |
| Clerk (`api.clerk.com`) | Token verification (JWKS), account deletion | |
| Neon Postgres | Users, paper accounts, fills, watchlists, alerts, journal, chats, daily AI use | Row-level security keyed to the Clerk user id. No broker data. |
| Zerodha Kite Connect (`api.kite.trade`) | Session exchange, holdings, positions, logout | Read-only calls only. |
| Upstox, FYERS, Angel One, Dhan, Groww, INDmoney, Binance | Same read-only role | Each user brings their own keys, so nothing per broker is set on the server. |
