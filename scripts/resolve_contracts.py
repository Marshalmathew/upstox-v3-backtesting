"""Upstox V3/V2 instrument & expired F&O contract resolver with local caching.

Implements Stage 1 resolution rules from `references/upstox-v3-api.md`:
- Analytics Token auth (`UPSTOX_ANALYTICS_TOKEN`) with OAuth fallback (`UPSTOX_ACCESS_TOKEN`).
- Conservative token-bucket throttling (20 req/s, 400 req/min, 1,800 req/30 min).
- Exponential backoff with jitter on HTTP 429 / 5xx; never retries 400 / 401 / 403.
- Local Parquet/JSON caching for Upstox NSE instrument master & V2 expired contracts.
"""

from __future__ import annotations

import gzip
import json
import os
import random
import threading
import time
from collections import deque
from dataclasses import dataclass
from datetime import date
from pathlib import Path
from typing import Any, Literal
from urllib.parse import quote

import pandas as pd
import requests

BASE_URL = "https://api.upstox.com"
INSTRUMENT_MASTER_URLS: dict[str, str] = {
    "NSE": "https://assets.upstox.com/market-quote/instruments/exchange/NSE.json.gz",
    "COMPLETE": "https://assets.upstox.com/market-quote/instruments/exchange/complete.json.gz",
}

NON_RETRYABLE_STATUS = {400, 401, 403, 404}
RETRYABLE_STATUS = {429, 500, 502, 503, 504}


class UpstoxAPIError(RuntimeError):
    """Raised on non-retryable Upstox API errors or exhausted retries."""

    def __init__(self, message: str, status_code: int | None = None, error_code: str | None = None) -> None:
        super().__init__(message)
        self.status_code = status_code
        self.error_code = error_code


def login_with_totp(
    api_key: str | None = None,
    api_secret: str | None = None,
    pin: str | None = None,
    totp_secret: str | None = None,
    redirect_uri: str = "https://127.0.0.1:5000/",
) -> str:
    """Headless automated login using Upstox TOTP API.

    Generates a 6-digit TOTP code and exchanges credentials for a fresh access token.
    """
    key = api_key or os.getenv("UPSTOX_API_KEY")
    secret = api_secret or os.getenv("UPSTOX_API_SECRET")
    user_pin = pin or os.getenv("UPSTOX_PIN")
    totp_sec = totp_secret or os.getenv("UPSTOX_TOTP_SECRET")

    if not (key and secret and user_pin and totp_sec):
        raise ValueError(
            "Missing TOTP credentials. Set UPSTOX_API_KEY, UPSTOX_API_SECRET, UPSTOX_PIN, and UPSTOX_TOTP_SECRET."
        )

    try:
        import pyotp
    except ImportError:
        raise ImportError("pyotp is required for headless TOTP login. Install with: pip install pyotp")

    totp_code = pyotp.TOTP(totp_sec.replace(" ", "").strip()).now()
    url = f"{BASE_URL}/v2/totp-login/authorization/token"
    headers = {
        "accept": "application/json",
        "Content-Type": "application/json",
        "x-api-key": key,
    }
    payload = {
        "totp": totp_code,
        "pin": str(user_pin),
        "client_id": key,
        "client_secret": secret,
        "redirect_uri": redirect_uri,
    }
    resp = requests.post(url, headers=headers, json=payload, timeout=15)
    if resp.status_code != 200:
        raise UpstoxAPIError(
            f"Headless TOTP login failed ({resp.status_code}): {resp.text}",
            status_code=resp.status_code,
        )

    data = resp.json()
    token = data.get("access_token") or data.get("data", {}).get("access_token")
    if not token:
        raise UpstoxAPIError(f"Could not extract access_token from response: {data}")
    return str(token).strip()


def load_upstox_token(token: str | None = None, allow_totp_auto_login: bool = True) -> str:
    """Resolve Upstox bearer token from argument or environment (Analytics Token preferred).

    If no token is found and allow_totp_auto_login is True, checks for TOTP credentials
    (UPSTOX_API_KEY, UPSTOX_API_SECRET, UPSTOX_PIN, UPSTOX_TOTP_SECRET) to perform automated
    daily headless login.
    """
    resolved = token or os.getenv("UPSTOX_ANALYTICS_TOKEN") or os.getenv("UPSTOX_ACCESS_TOKEN")
    if resolved and resolved.strip():
        return resolved.strip()

    if allow_totp_auto_login:
        if (
            os.getenv("UPSTOX_API_KEY")
            and os.getenv("UPSTOX_API_SECRET")
            and os.getenv("UPSTOX_PIN")
            and os.getenv("UPSTOX_TOTP_SECRET")
        ):
            try:
                new_token = login_with_totp()
                os.environ["UPSTOX_ACCESS_TOKEN"] = new_token
                return new_token
            except Exception:
                pass

    raise OSError(
        "Missing Upstox token. Set UPSTOX_ANALYTICS_TOKEN (preferred for historical data) "
        "or UPSTOX_ACCESS_TOKEN (or set UPSTOX_API_KEY, UPSTOX_API_SECRET, UPSTOX_PIN, UPSTOX_TOTP_SECRET for headless auto-login)."
    )


def encode_instrument_key(instrument_key: str) -> str:
    """URL-encode Upstox instrument keys (including `|` -> `%7C` and spaces -> `%20`)."""
    return quote(instrument_key, safe="")


class SlidingWindowRateLimiter:
    """Enforces Upstox multi-window API rate budgets conservatively.

    Official standard API limits: 50/sec, 500/min, 2,000/30 min.
    Conservative defaults: 20/sec, 400/min, 1,800/30 min.
    """

    def __init__(
        self,
        max_per_sec: int = 20,
        max_per_min: int = 400,
        max_per_30min: int = 1800,
    ) -> None:
        self.windows: list[tuple[float, int, deque[float]]] = [
            (1.0, max_per_sec, deque()),
            (60.0, max_per_min, deque()),
            (1800.0, max_per_30min, deque()),
        ]
        self._lock = threading.Lock()

    def acquire(self) -> None:
        while True:
            with self._lock:
                now = time.monotonic()
                sleep_for = 0.0
                for window_sec, limit, timestamps in self.windows:
                    cutoff = now - window_sec
                    while timestamps and timestamps[0] <= cutoff:
                        timestamps.popleft()
                    if len(timestamps) >= limit:
                        wait = (timestamps[0] + window_sec) - now
                        sleep_for = max(sleep_for, wait)
                if sleep_for <= 0:
                    ts = time.monotonic()
                    for _, _, timestamps in self.windows:
                        timestamps.append(ts)
                    return
            time.sleep(sleep_for + 0.01)


class UpstoxHTTPClient:
    """Thin, rate-limited GET client for Upstox V3 and V2 market-data endpoints."""

    def __init__(
        self,
        token: str | None = None,
        *,
        base_url: str = BASE_URL,
        timeout_sec: float = 30.0,
        max_retries: int = 5,
        rate_limiter: SlidingWindowRateLimiter | None = None,
        session: requests.Session | None = None,
    ) -> None:
        self._token = load_upstox_token(token)
        self.base_url = base_url.rstrip("/")
        self.timeout_sec = timeout_sec
        self.max_retries = max_retries
        self.rate_limiter = rate_limiter or SlidingWindowRateLimiter()
        self.session = session or requests.Session()
        self.session.headers.update(
            {
                "Accept": "application/json",
                "Content-Type": "application/json",
                "Authorization": f"Bearer {self._token}",
            }
        )

    def get_json(self, path: str, params: dict[str, Any] | None = None) -> dict[str, Any]:
        """Execute a throttled GET request with exponential backoff on 429/5xx."""
        url = path if path.startswith("http") else f"{self.base_url}{path}"

        for attempt in range(self.max_retries + 1):
            self.rate_limiter.acquire()
            try:
                resp = self.session.get(url, params=params, timeout=self.timeout_sec)
            except requests.RequestException as exc:
                if attempt >= self.max_retries:
                    raise UpstoxAPIError(f"Network error calling {path}: {exc}") from exc
                self._backoff_sleep(attempt)
                continue

            if resp.status_code == 200:
                payload = resp.json()
                if isinstance(payload, dict) and payload.get("status") == "error":
                    errors = payload.get("errors") or []
                    code = errors[0].get("errorCode") if errors else None
                    msg = errors[0].get("message") if errors else str(payload)
                    raise UpstoxAPIError(
                        f"Upstox API error on {path} [{code}]: {msg}",
                        status_code=200,
                        error_code=code,
                    )
                return payload

            error_code, error_msg = self._extract_error(resp)
            if resp.status_code in NON_RETRYABLE_STATUS:
                hint = ""
                if error_code == "UDAPI1149":
                    hint = " (Upstox Plus subscription required for V2 Expired Instruments API.)"
                elif error_code == "UDAPI1020":
                    hint = " (Check V2 vs V3 interval syntax.)"
                raise UpstoxAPIError(
                    f"HTTP {resp.status_code} on {path} [{error_code}]: {error_msg}{hint}",
                    status_code=resp.status_code,
                    error_code=error_code,
                )

            if resp.status_code in RETRYABLE_STATUS and attempt < self.max_retries:
                retry_after = resp.headers.get("Retry-After")
                self._backoff_sleep(attempt, retry_after=retry_after)
                continue

            raise UpstoxAPIError(
                f"HTTP {resp.status_code} on {path} after {attempt + 1} attempts [{error_code}]: {error_msg}",
                status_code=resp.status_code,
                error_code=error_code,
            )

        raise UpstoxAPIError(f"Exhausted retries calling {path}")

    @staticmethod
    def _extract_error(resp: requests.Response) -> tuple[str | None, str]:
        try:
            body = resp.json()
            errors = body.get("errors") or []
            if errors and isinstance(errors, list):
                return errors[0].get("errorCode"), str(errors[0].get("message", ""))
            return None, str(body)
        except ValueError:
            return None, resp.text[:300]

    @staticmethod
    def _backoff_sleep(attempt: int, retry_after: str | None = None) -> None:
        if retry_after:
            try:
                delay = max(1.0, float(retry_after))
                time.sleep(delay)
                return
            except ValueError:
                pass
        base_delay = 2.0 ** (attempt + 1)  # 2s, 4s, 8s, 16s, 32s
        jitter = random.uniform(0.0, 0.5 * base_delay)
        time.sleep(base_delay + jitter)


# ---------------------------------------------------------------------------
# Instrument Master & Expired Contract Resolver
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class ExpiredContractMeta:
    underlying_key: str
    instrument_key: str
    trading_symbol: str
    expiry: str
    lot_size: int
    tick_size: float
    instrument_type: str
    strike_price: float | None = None


class UpstoxContractResolver:
    """Resolves active NSE equities/indices and V2 expired F&O contracts with local cache."""

    def __init__(
        self,
        client: UpstoxHTTPClient | None = None,
        *,
        data_root: str | Path = "data/raw",
    ) -> None:
        self.client = client
        self.data_root = Path(data_root)
        self.instruments_dir = self.data_root / "instruments"
        self.expired_meta_dir = self.data_root / "metadata" / "expired_contracts"
        self.instruments_dir.mkdir(parents=True, exist_ok=True)
        self.expired_meta_dir.mkdir(parents=True, exist_ok=True)

    # ---- Active NSE Instrument Master ----

    def load_instrument_master(
        self,
        exchange: Literal["NSE", "COMPLETE"] = "NSE",
        *,
        as_of_date: date | None = None,
        force_refresh: bool = False,
    ) -> pd.DataFrame:
        """Download and cache the daily Upstox instrument master snapshot as Parquet."""
        snap_date = (as_of_date or date.today()).isoformat()
        cache_path = self.instruments_dir / f"{exchange.lower()}_instruments_{snap_date}.parquet"

        if cache_path.exists() and not force_refresh:
            return pd.read_parquet(cache_path)

        url = INSTRUMENT_MASTER_URLS[exchange]
        resp = requests.get(url, timeout=60)
        resp.raise_for_status()
        raw_bytes = gzip.decompress(resp.content)
        records = json.loads(raw_bytes.decode("utf-8"))
        df = pd.DataFrame(records)
        df.to_parquet(cache_path, index=False)
        return df

    def resolve_active_equity(
        self,
        symbol_or_isin: str,
        *,
        master_df: pd.DataFrame | None = None,
    ) -> dict[str, Any]:
        """Resolve an active NSE cash equity by trading_symbol or ISIN.

        Note: Upstox's live master resolves currently listed equities only.
        Log a survivorship-bias warning when backtesting contemporary universes.
        """
        df = master_df if master_df is not None else self.load_instrument_master("NSE")
        eq = df[df["segment"] == "NSE_EQ"]
        target = symbol_or_isin.strip().upper()

        match = eq[
            (eq["trading_symbol"].astype(str).str.upper() == target)
            | (eq["isin"].astype(str).str.upper() == target)
        ]
        if match.empty:
            raise KeyError(f"Active NSE_EQ instrument not found for '{symbol_or_isin}'.")
        row = match.iloc[0]
        return {
            "instrument_key": str(row["instrument_key"]),
            "trading_symbol": str(row["trading_symbol"]),
            "isin": str(row.get("isin", "")),
            "name": str(row.get("name", "")),
            "lot_size": int(row.get("lot_size", 1)),
            "tick_size": float(row.get("tick_size", 0.05)),
        }

    def resolve_active_index(
        self,
        index_name: str,
        *,
        master_df: pd.DataFrame | None = None,
    ) -> str:
        """Resolve an NSE_INDEX instrument key (e.g., 'Nifty 50' -> 'NSE_INDEX|Nifty 50')."""
        df = master_df if master_df is not None else self.load_instrument_master("NSE")
        idx = df[df["segment"] == "NSE_INDEX"]
        target = index_name.strip().lower()
        match = idx[
            (idx["name"].astype(str).str.lower() == target)
            | (idx["trading_symbol"].astype(str).str.lower() == target)
        ]
        if match.empty:
            raise KeyError(f"Active NSE_INDEX instrument not found for '{index_name}'.")
        return str(match.iloc[0]["instrument_key"])

    # ---- V2 Expired Instruments API ----

    def _require_client(self) -> UpstoxHTTPClient:
        if self.client is None:
            self.client = UpstoxHTTPClient()
        return self.client

    @staticmethod
    def _safe_slug(key: str) -> str:
        return "".join(ch if ch.isalnum() or ch in ("-", "_") else "_" for ch in key).strip("_")

    def get_expired_expiries(
        self,
        underlying_key: str,
        *,
        from_date: str | None = None,
        to_date: str | None = None,
        force_refresh: bool = False,
    ) -> list[str]:
        """List available expired F&O expiry dates (YYYY-MM-DD) for an underlying via V2."""
        slug = self._safe_slug(underlying_key)
        cache_path = self.expired_meta_dir / f"expiries_{slug}.json"

        expiries: list[str]
        if cache_path.exists() and not force_refresh:
            expiries = json.loads(cache_path.read_text(encoding="utf-8"))
        else:
            client = self._require_client()
            payload = client.get_json(
                "/v2/expired-instruments/expiries",
                params={"instrument_key": underlying_key},
            )
            expiries = sorted(str(x) for x in payload.get("data", []))
            cache_path.write_text(json.dumps(expiries, indent=2), encoding="utf-8")

        if from_date:
            f_str = str(from_date)[:10]
            expiries = [d for d in expiries if d >= f_str]
        if to_date:
            t_str = str(to_date)[:10]
            expiries = [d for d in expiries if d <= t_str]
        return expiries

    def get_expired_contracts(
        self,
        underlying_key: str,
        expiry_date: str,
        *,
        contract_type: Literal["future", "option"] = "future",
        force_refresh: bool = False,
    ) -> list[ExpiredContractMeta]:
        """Fetch and cache V2 expired futures or options contract metadata for an expiry."""
        slug = self._safe_slug(underlying_key)
        cache_path = self.expired_meta_dir / f"{contract_type}_{slug}_{expiry_date}.json"

        raw_contracts: list[dict[str, Any]]
        if cache_path.exists() and not force_refresh:
            raw_contracts = json.loads(cache_path.read_text(encoding="utf-8"))
        else:
            client = self._require_client()
            endpoint = f"/v2/expired-instruments/{contract_type}/contract"
            payload = client.get_json(
                endpoint,
                params={"instrument_key": underlying_key, "expiry_date": expiry_date},
            )
            raw_contracts = payload.get("data", []) or []
            cache_path.write_text(json.dumps(raw_contracts, indent=2), encoding="utf-8")

        results: list[ExpiredContractMeta] = []
        for item in raw_contracts:
            raw_tick = float(item.get("tick_size", 0.05))
            norm_tick = raw_tick / 100.0 if raw_tick > 1.0 else raw_tick
            results.append(
                ExpiredContractMeta(
                    underlying_key=underlying_key,
                    instrument_key=str(item["instrument_key"]),
                    trading_symbol=str(item.get("trading_symbol", item["instrument_key"])),
                    expiry=str(item.get("expiry", expiry_date)),
                    lot_size=int(item.get("lot_size", 1)),
                    tick_size=norm_tick,
                    instrument_type=str(item.get("instrument_type", contract_type.upper())),
                    strike_price=(
                        float(item["strike_price"])
                        if item.get("strike_price") is not None
                        else None
                    ),
                )
            )
        return results

    def build_expired_futures_schedule(
        self,
        underlying_key: str,
        *,
        from_date: str | None = None,
        to_date: str | None = None,
        force_refresh: bool = False,
    ) -> pd.DataFrame:
        """Resolve all expired monthly futures contracts for an underlying into a DataFrame."""
        expiries = self.get_expired_expiries(
            underlying_key,
            from_date=from_date,
            to_date=to_date,
            force_refresh=force_refresh,
        )
        rows: list[dict[str, Any]] = []
        for exp in expiries:
            contracts = self.get_expired_contracts(
                underlying_key,
                exp,
                contract_type="future",
                force_refresh=force_refresh,
            )
            for c in contracts:
                rows.append(
                    {
                        "underlying_key": c.underlying_key,
                        "instrument_key": c.instrument_key,
                        "trading_symbol": c.trading_symbol,
                        "expiry": c.expiry,
                        "lot_size": c.lot_size,
                        "tick_size": c.tick_size,
                        "instrument_type": c.instrument_type,
                    }
                )

        if not rows:
            return pd.DataFrame(
                columns=[
                    "underlying_key",
                    "instrument_key",
                    "trading_symbol",
                    "expiry",
                    "lot_size",
                    "tick_size",
                    "instrument_type",
                ]
            )
        return pd.DataFrame(rows).sort_values("expiry").reset_index(drop=True)
