# Upstox V3, Expired F&O & Utility API Reference

Implemented in `scripts/resolve_contracts.py`, `scripts/fetch_candles.py`,
`scripts/nse_calendar.py`, `scripts/calibrate_broker.py`, and
`scripts/archive_expired_fo.py`.

Base URL: `https://api.upstox.com`

Required headers on all authenticated requests:
```http
Accept: application/json
Content-Type: application/json
Authorization: Bearer <TOKEN>
```

## 1. Authentication Strategy

| Token Type | Env Var | Expiry | Static IP Required? | Backtest Use |
|---|---|---|---|---|
| **Analytics Token** (Preferred) | `UPSTOX_ANALYTICS_TOKEN` | 1 year | **No** (Historical Data, Quotes, Market Info, Option Chain) | Read-only bulk historical ingestion; zero daily login friction |
| Standard OAuth Access Token | `UPSTOX_ACCESS_TOKEN` | Next day 03:30 IST | Only for order/account APIs | Fallback when Analytics Token is unavailable or calling Charges/Margin APIs |

Notes:
- `load_upstox_token()` prefers `UPSTOX_ANALYTICS_TOKEN` and falls back to `UPSTOX_ACCESS_TOKEN`.
- Never commit `.env` or print tokens in exception tracebacks.

## 2. Active Instruments — Historical Candle Data V3

Used for active NSE cash equities (`NSE_EQ`), indices (`NSE_INDEX`), and active
F&O contracts (`NSE_FO`).

### Endpoints
- **Date range:** `GET /v3/historical-candle/{instrument_key}/{unit}/{interval}/{to_date}/{from_date}`
- **Up to end date:** `GET /v3/historical-candle/{instrument_key}/{unit}/{interval}/{to_date}`
- **Current session intraday:** `GET /v3/historical-candle/intraday/{instrument_key}/{unit}/{interval}`

### Path Parameters
- `instrument_key`: URL-encode `|` -> `%7C` and spaces -> `%20` via `encode_instrument_key()` (e.g. `NSE_EQ%7CINE002A01018`, `NSE_INDEX%7CNifty%2050`).
- `unit`: `minutes` | `hours` | `days` | `weeks` | `months`
- `interval`: `1..300` for `minutes`, `1..5` for `hours`, `1` for `days`/`weeks`/`months`.
- `to_date` / `from_date`: `YYYY-MM-DD`. **`to_date` MUST precede `from_date`.**

### V3 History Depth & Auto-Chunking Limits

| `unit` | `interval` | Historical Depth | Max Window per Request | Safe Chunk Size (`fetch_candles.py`) |
|---|---|---|---|---|
| `minutes` | `1` – `15` | Jan 2022 onward | 1 month | 28 calendar days |
| `minutes` | `16` – `300` | Jan 2022 onward | 1 quarter | 85 calendar days |
| `hours` | `1` – `5` | Jan 2022 onward | 1 quarter | 85 calendar days |
| `days` | `1` | Jan 2000 onward | 1 decade | 9 years (3,285 days) |
| `weeks` / `months` | `1` | Jan 2000 onward | No limit | Full range |

## 3. Expired Futures & Options — V2 Expired Instruments API

Requires an **Upstox Plus** subscription (returns `UDAPI1149` otherwise).
Active V3 endpoints do **not** serve expired derivatives.

- **Rolling Lookback Ceiling:** Documented as ~6 months, but empirically check
  `/v2/expired-instruments/expiries` — live depth can reach ~2 years, with
  occasional empty or dirty older strikes. Run `scripts/archive_expired_fo.py`
  on a weekly cron schedule to accumulate multi-year local Parquet history
  before contracts roll off Upstox's servers.

### 3-Step Resolution & Fetch Sequence
1. **List expired expiries:**
   `GET /v2/expired-instruments/expiries?instrument_key={underlying_key}`
2. **Fetch expired contract metadata:**
   - Futures: `GET /v2/expired-instruments/future/contract?instrument_key={underlying_key}&expiry_date={YYYY-MM-DD}`
   - Options: `GET /v2/expired-instruments/option/contract?instrument_key={underlying_key}&expiry_date={YYYY-MM-DD}`
   - Extract `instrument_key` (e.g., `NSE_FO|73507|24-04-2025`), `lot_size`, `tick_size`, `expiry`, `strike_price`, `instrument_type`.
   - **Per-Contract `lot_size` Resolution:** Always read `lot_size` from each contract's metadata/row instead of hardcoding a static value — NSE revises lot sizes over time (for example, `KALYANKJIL` changed twice over 2 years: `775 → 1,175 → 1,350`).
3. **Fetch expired historical OHLCV candles:**
   `GET /v2/expired-instruments/historical-candle/{expired_instrument_key}/{interval}/{to_date}/{from_date}`
   - Supported V2 intervals in `fetch_candles.py`: `1minute`, `3minute`, `5minute`, `15minute`, `30minute`, `day`, `week`, `month`.
   - **Automatic `UDAPI1020` Fallback:** If Upstox rejects `3minute`/`5minute`/`15minute`/`30minute` with `UDAPI1020`, `fetch_v2_expired_contract()` automatically fetches `1minute` candles and resamples locally via `resample_ist_candles()` anchored strictly to `09:15 IST`.
   - For multi-month option backtests, always use `fetch_expired_option_chain()` to pull **spot-anchored `ATM ± N` strike bands** with `max_contracts_this_run` quota budgeting, resumable checkpoints, and `skip_dirty_contracts=True` (records bad historical contracts in `fetch_summary["skipped_dirty_contracts"]`).

### Public API Cheat Sheet

```python
# resolve_contracts.py
resolver.get_expired_contracts(underlying_key, expiry_date, *, contract_type="option")  # not kind=
# ExpiredContractMeta fields: underlying_key, instrument_key, trading_symbol,
#   expiry, lot_size, tick_size, instrument_type (not .option_type), strike_price

# fetch_candles.py
fetcher.fetch_v2_expired_contract(underlying_key, contract, *, from_date, to_date=None, interval="day")
df, summary = fetcher.fetch_expired_option_chain(
    resolver, underlying_key, *, from_date, to_date,
    interval="5minute", strikes_each_side=10, skip_dirty_contracts=True,
)  # summary["skipped_dirty_contracts"] lists any OHLC-integrity failures skipped

# option_greeks.py
iv = option_greeks.implied_vol(price, f, k, t, r, is_call)  # float; NaN if invalid
```

### Key V2 Expired Error Codes
- `UDAPI1020`: Invalid `interval` (check V2 vs V3 syntax; triggers automatic 1m resampling fallback).
- `UDAPI1021` / `UDAPI100011`: Malformed or unrecognized instrument key.
- `UDAPI1022` / `UDAPI1088`: Missing `to_date` or malformed `YYYY-MM-DD` date.
- `UDAPI1149`: Upstox Plus plan required.

## 4. Utility Endpoints (Calendar & Live Broker Calibration)

- **Exchange Holidays (`scripts/nse_calendar.py`):**
  `GET /v2/market/holidays` — `NSECalendar.sync_from_upstox()` caches current-year NSE `TRADING_HOLIDAY` closures and `SPECIAL_TIMING` windows (e.g., Muhurat sessions) while ignoring `SETTLEMENT_HOLIDAY` dates (trading stays open).
- **Live Fee Calibration (`scripts/calibrate_broker.py`):**
  `GET /v2/charges/brokerage` — verifies local `NSECostCalculator(CostRegime.CURRENT_2026)` against live Upstox brokerage, NSE txn + IPFT, SEBI, STT, stamp duty, and GST.
- **Live Margin Calibration (`scripts/calibrate_broker.py`):**
  `POST /v2/charges/margin` — verifies live SPAN + exposure and hedged option-spread margin relief against `NSEMarginModel`.

## 5. Response Schema & Post-Fetch Sanitization

Candle arrays have 7 columns: `[timestamp, open, high, low, close, volume, open_interest]`.

Mandatory sanitization in `normalize_candles()`:
1. Parse `timestamp` as timezone-aware `Asia/Kolkata` (`+05:30`).
2. Sort strictly ascending by `timestamp` (API returns newest-first).
3. Deduplicate on `timestamp` (`keep="last"`).
4. Assert `high >= max(open, close)`, `low <= min(open, close)`, `volume >= 0`.
5. For intraday bars, strip off-session ticks outside `09:15:00` to `15:29:59 IST` unless explicitly studying special sessions.

## 6. Rate Limits & Partitioned Parquet Layout

Official standard limits: **50 req/s**, **500 req/min**, **2,000 req/30 min**.
`SlidingWindowRateLimiter` throttles conservatively to **20 req/s**, **400 req/min**, **1,800 req/30 min**, with jittered exponential backoff (`2s, 4s, 8s, 16s, 32s`, max 5 retries) on HTTP `429`/`5xx` and zero retries on `400`/`401`/`403`/`404`.

```text
data/raw/
├── instruments/                              # Daily NSE instrument master Parquet snapshots
├── candles/
│   ├── nse_eq/{interval}/{isin}.parquet
│   ├── nse_index/{interval}/{symbol}.parquet
│   ├── nse_fo_expired/{interval}/{underlying}/{expiry}_{symbol}.parquet
│   └── nse_fo_expired_options/{interval}/{underlying}/{expiry}/{expiry}_{symbol}.parquet
└── metadata/
    ├── expired_contracts/                    # Cached V2 expiry lists & contract metadata
    ├── holidays/                             # Cached /v2/market/holidays JSON snapshots
    ├── fetch_manifest.json                   # Incremental fetch & resample ledger
    └── archive_state.json                    # Rolling F&O archiver coverage history
```
