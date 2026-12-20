"""GS Quant-inspired multi-asset local backtesting engine for NSE equities,
futures, and multi-leg intraday/daily options.

Milestone 3.3 upgrade (backwards-compatible with v1 daily equity/futures APIs):
1. Contract-keyed `PortfolioState.positions` (`dict[contract, Position]`) so
   multi-leg option structures (straddles, strangles, spreads, iron condors)
   and hedged futures/option books coexist without overwriting each other.
2. Generalized `ClockGatedDataHandler` supporting both daily (`date`) and
   intraday (`timestamp` in `Asia/Kolkata`) bars, plus causal underlying spot
   and option-chain queries (`get_spot_price`, `get_option_chain`).
3. Full NSE options accounting: upfront long premium debit, short premium credit
   with hedged-spread margin relief, zero futures-style MTM sweeps on options,
   and explicit `square_off` vs. `hold_to_expiry` expiry settlement (OTM ₹0
   worthless expiry & ITM intrinsic settlement with post-Apr 2026 0.15% STT).
4. Protective risk orders (`ProtectiveOrder`: stop-loss, take-profit, trailing
   stop) with gap-through open fills and conservative worst-case SL-first
   tie-breaking when both SL and TP fall inside the same bar's [low, high].
5. Liquidity guards: circuit-locked bar deferral (`O == H == L == C` with
   zero volume) and causal trailing `ADV_20` participation capping.
6. Exact rupee-level reconciliation (`reconciliation_gap_inr == 0.0`) across
   cash equities, futures rolls, and multi-leg options.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Callable
from dataclasses import dataclass, field, replace
from datetime import time as dt_time
from typing import Any, Literal

import numpy as np
import pandas as pd
from nse_costs_and_rolls import (
    CostBreakdown,
    CostRegime,
    ExecutionStyle,
    NSECostCalculator,
    OptionExerciseBreakdown,
    OptionType,
    RollEvent,
    Segment,
    Side,
)

# ---------------------------------------------------------------------------
# 1. Clock-Gated DataHandler (Daily + Intraday + Option Chain Support)
# ---------------------------------------------------------------------------

class LookaheadAccessError(RuntimeError):
    """Raised whenever strategy or action code attempts to read future data."""


def _normalize_phase(phase: str) -> Literal["open", "close"]:
    if phase in ("open", "bar_open"):
        return "open"
    if phase in ("close", "bar_close"):
        return "close"
    raise ValueError(f"Invalid clock phase '{phase}'. Expected 'open'/'bar_open' or 'close'/'bar_close'.")


def _normalize_naive_date(val: Any) -> pd.Timestamp:
    ts = pd.Timestamp(val)
    if ts.tzinfo is not None:
        ts = ts.tz_convert("Asia/Kolkata").tz_localize(None)
    return ts.normalize()


def _parse_option_type(val: Any) -> OptionType | None:
    if val is None or (isinstance(val, float) and np.isnan(val)):
        return None
    if isinstance(val, OptionType):
        return val
    s = str(val).strip().upper()
    if s in ("CE", "CALL"):
        return OptionType.CE
    if s in ("PE", "PUT"):
        return OptionType.PE
    return None


class ClockGatedDataHandler:
    """Enforces a strict monotonic simulation clock over daily or intraday bars.

    - During phase == 'open' (or 'bar_open') at timestamp `t`:
        * Signal history is strictly truncated to timestamps < t.
        * Execution & spot quotes at `t` expose ONLY 'open' (H/L/C blocked).
    - During phase == 'close' (or 'bar_close') at timestamp `t`:
        * Signal history is visible through timestamps <= t.
        * Full OHLCV quotes are visible for timestamps <= t.
    """

    def __init__(
        self,
        signal_df: pd.DataFrame,
        execution_df: pd.DataFrame | None = None,
        *,
        contracts_df: pd.DataFrame | None = None,
        spot_df: pd.DataFrame | None = None,
        date_col: str = "date",
        timestamp_col: str = "timestamp",
        symbol_col: str = "symbol",
        timeline_from_signal_only: bool = False,
    ) -> None:
        self.date_col = date_col
        self.timestamp_col = timestamp_col
        self.symbol_col = symbol_col

        # Auto-detect intraday mode if timestamp_col exists and has non-midnight times
        self.is_intraday = self._detect_intraday(signal_df, execution_df, contracts_df, spot_df)
        self._time_col = timestamp_col if self.is_intraday else date_col

        self._signal_df = self._prepare_frame(signal_df, require_contract=False)
        if execution_df is None:
            self._execution_df = self._prepare_frame(self._signal_df, require_contract=True)
        else:
            self._execution_df = self._prepare_frame(execution_df, require_contract=True)

        # Build fast lookups keyed by (bar_ts, contract) and (bar_ts, symbol)
        self._contracts_lookup: dict[tuple[pd.Timestamp, str], pd.Series] = {}
        self._contracts_by_ts: dict[pd.Timestamp, list[pd.Series]] = {}
        if contracts_df is not None and not contracts_df.empty:
            cdf = self._prepare_frame(contracts_df, require_contract=True)
            for _, row in cdf.iterrows():
                ts = row["_bar_ts"]
                c_key = str(row["contract"])
                self._contracts_lookup[(ts, c_key)] = row
                self._contracts_by_ts.setdefault(ts, []).append(row)

        self._exec_lookup: dict[tuple[pd.Timestamp, str], pd.Series] = {}
        for _, row in self._execution_df.iterrows():
            ts = row["_bar_ts"]
            sym = str(row[symbol_col])
            c_key = str(row["contract"])
            self._exec_lookup[(ts, sym)] = row
            if (ts, c_key) not in self._contracts_lookup:
                self._contracts_lookup[(ts, c_key)] = row
                self._contracts_by_ts.setdefault(ts, []).append(row)

        # Optional underlying spot OHLCV table (critical for options moneyness & expiry)
        self._spot_lookup: dict[tuple[pd.Timestamp, str], pd.Series] = {}
        self._spot_df: pd.DataFrame | None = None
        if spot_df is not None and not spot_df.empty:
            sdf = self._prepare_frame(spot_df, require_contract=False)
            self._spot_df = sdf
            for _, row in sdf.iterrows():
                self._spot_lookup[(row["_bar_ts"], str(row[symbol_col]))] = row

        # Precompute strictly causal trailing 20-day median daily traded value (ADV_20)
        self._adv20_lookup: dict[tuple[pd.Timestamp, str], float] = self._compute_causal_adv20()

        # Unified sorted simulation clock calendar
        if timeline_from_signal_only:
            all_ts: set[pd.Timestamp] = set(self._signal_df["_bar_ts"].unique())
        else:
            all_ts = set(self._execution_df["_bar_ts"].unique())
            all_ts.update(self._contracts_by_ts.keys())
            if self._spot_df is not None:
                all_ts.update(self._spot_df["_bar_ts"].unique())
        self._calendar: list[pd.Timestamp] = sorted(all_ts)

        self._current_ts: pd.Timestamp | None = None
        self._phase: Literal["open", "close"] = "open"

    def _detect_intraday(self, *frames: pd.DataFrame | None) -> bool:
        for f in frames:
            if f is not None and not f.empty and self.timestamp_col in f.columns:
                ts = pd.to_datetime(f[self.timestamp_col])
                if hasattr(ts.dt, "time"):
                    # Intraday if any bar has non-midnight time
                    if (ts.dt.hour != 0).any() or (ts.dt.minute != 0).any() or (ts.dt.second != 0).any():
                        return True
        return False

    def _prepare_frame(self, df_in: pd.DataFrame, *, require_contract: bool) -> pd.DataFrame:
        df = df_in.copy()
        if self.symbol_col not in df.columns:
            df[self.symbol_col] = "DEFAULT"

        if self.is_intraday:
            if self.timestamp_col in df.columns:
                bar_ts = pd.to_datetime(df[self.timestamp_col])
            elif self.date_col in df.columns:
                bar_ts = pd.to_datetime(df[self.date_col])
            else:
                raise ValueError(f"Frame missing '{self.timestamp_col}' / '{self.date_col}'.")
            if getattr(bar_ts.dt, "tz", None) is not None:
                bar_ts = bar_ts.dt.tz_convert("Asia/Kolkata").dt.tz_localize(None)
            df["_bar_ts"] = bar_ts
            if self.date_col not in df.columns:
                df[self.date_col] = bar_ts.dt.normalize()
            else:
                d_col = pd.to_datetime(df[self.date_col])
                if getattr(d_col.dt, "tz", None) is not None:
                    d_col = d_col.dt.tz_convert("Asia/Kolkata").dt.tz_localize(None)
                df[self.date_col] = d_col.dt.normalize()
        else:
            if self.date_col in df.columns:
                d_col = pd.to_datetime(df[self.date_col])
            elif self.timestamp_col in df.columns:
                d_col = pd.to_datetime(df[self.timestamp_col])
            else:
                raise ValueError(f"Frame missing '{self.date_col}'.")
            if getattr(d_col.dt, "tz", None) is not None:
                d_col = d_col.dt.tz_convert("Asia/Kolkata").dt.tz_localize(None)
            df[self.date_col] = d_col.dt.normalize()
            df["_bar_ts"] = df[self.date_col]

        if require_contract:
            if "contract" not in df.columns:
                df["contract"] = df[self.symbol_col].astype(str)
            if "lot_size" not in df.columns:
                df["lot_size"] = 1
            if "tick_size" not in df.columns:
                df["tick_size"] = 0.05

        sort_cols = ["_bar_ts", "contract"] if "contract" in df.columns else ["_bar_ts", self.symbol_col]
        return df.sort_values(sort_cols).reset_index(drop=True)

    def _compute_causal_adv20(self) -> dict[tuple[pd.Timestamp, str], float]:
        """Compute strictly causal trailing 20-session median traded value per contract."""
        if self._execution_df.empty or "volume" not in self._execution_df.columns:
            return {}
        work = self._execution_df[[self.date_col, "contract", "close", "volume"]].copy()
        work["traded_val"] = work["close"].astype("float64") * work["volume"].astype("float64")
        daily = (
            work.groupby(["contract", self.date_col], sort=True)["traded_val"]
            .sum()
            .reset_index()
            .sort_values(["contract", self.date_col])
        )
        # Shift by 1 day so day t uses ONLY strictly prior sessions (<= t - 1)
        daily["adv_20"] = (
            daily.groupby("contract", sort=False)["traded_val"]
            .transform(lambda s: s.shift(1).rolling(20, min_periods=5).median())
        )
        out: dict[tuple[pd.Timestamp, str], float] = {}
        for _, r in daily.dropna(subset=["adv_20"]).iterrows():
            out[(pd.Timestamp(r[self.date_col]).normalize(), str(r["contract"]))] = float(r["adv_20"])
        return out

    @property
    def calendar(self) -> list[pd.Timestamp]:
        return list(self._calendar)

    @property
    def current_timestamp(self) -> pd.Timestamp:
        if self._current_ts is None:
            raise RuntimeError("Simulation clock has not been initialized.")
        return self._current_ts

    @property
    def current_date(self) -> pd.Timestamp:
        return self.current_timestamp.normalize()

    @property
    def phase(self) -> Literal["open", "close"]:
        return self._phase

    def reset_clock(self) -> None:
        self._current_ts = None
        self._phase = "open"

    def set_clock(self, ts: pd.Timestamp, phase: Literal["open", "close", "bar_open", "bar_close"]) -> None:
        norm_phase = _normalize_phase(phase)
        ts_val = pd.Timestamp(ts)
        if ts_val.tzinfo is not None:
            ts_val = ts_val.tz_convert("Asia/Kolkata").tz_localize(None)
        if not self.is_intraday:
            ts_val = ts_val.normalize()

        if self._current_ts is not None:
            if ts_val < self._current_ts:
                raise LookaheadAccessError(
                    f"Clock cannot move backward from {self._current_ts} to {ts_val}."
                )
            if ts_val == self._current_ts and self._phase == "close" and norm_phase == "open":
                raise LookaheadAccessError(
                    f"Clock cannot move backward from close to open at {ts_val}."
                )
        self._current_ts = ts_val
        self._phase = norm_phase

    def get_signal_history(
        self,
        symbol: str | None = None,
        *,
        lookback_bars: int | None = None,
    ) -> pd.DataFrame:
        """Return causal signal history visible at the current simulation clock."""
        ts = self.current_timestamp
        if self._phase == "open":
            mask = self._signal_df["_bar_ts"] < ts
        else:
            mask = self._signal_df["_bar_ts"] <= ts

        if symbol is not None:
            mask = mask & (self._signal_df[self.symbol_col] == symbol)

        sliced = self._signal_df.loc[mask].drop(columns=["_bar_ts"], errors="ignore").copy()
        if lookback_bars is not None and not sliced.empty:
            if symbol is not None:
                sliced = sliced.tail(lookback_bars)
            else:
                tcol = self.timestamp_col if (self.is_intraday and self.timestamp_col in sliced.columns) else self.date_col
                recent = sorted(sliced[tcol].unique())[-lookback_bars:]
                sliced = sliced[sliced[tcol].isin(recent)]
        return sliced.reset_index(drop=True)

    def get_available_symbols(self) -> list[str]:
        ts = self.current_timestamp
        sub = self._execution_df[self._execution_df["_bar_ts"] == ts]
        return sorted(sub[self.symbol_col].astype(str).unique().tolist())

    def get_execution_price(
        self,
        symbol: str,
        field: Literal["open", "high", "low", "close"] = "open",
    ) -> float:
        """Return raw execution price for `symbol` at current clock (blocks future OHLC at open)."""
        if self._phase == "open" and field != "open":
            raise LookaheadAccessError(
                f"Cannot read '{field}' price at {self.current_timestamp} during 'open' phase."
            )
        row = self._exec_lookup.get((self.current_timestamp, symbol))
        if row is None:
            raise KeyError(f"No execution bar for symbol '{symbol}' at {self.current_timestamp}.")
        return float(row[field])

    def get_contract_row(self, contract: str) -> pd.Series | None:
        """Return contract bar at current clock (drops H/L/C/volume/OI during 'open' phase)."""
        row = self._contracts_lookup.get((self.current_timestamp, contract))
        if row is None:
            return None
        if self._phase == "open":
            return row.drop(
                labels=["high", "low", "close", "volume", "open_interest"],
                errors="ignore",
            )
        return row

    def get_contract_price(
        self,
        contract: str,
        field: Literal["open", "high", "low", "close"] = "open",
    ) -> float:
        """Return raw price for a specific contract at current simulation clock."""
        if self._phase == "open" and field != "open":
            raise LookaheadAccessError(
                f"Cannot read contract '{field}' at {self.current_timestamp} during 'open' phase."
            )
        row = self._contracts_lookup.get((self.current_timestamp, contract))
        if row is None:
            raise KeyError(f"No quote for contract '{contract}' at {self.current_timestamp}.")
        return float(row[field])

    def get_spot_price(
        self,
        symbol: str,
        field: Literal["open", "high", "low", "close"] = "close",
    ) -> float | None:
        """Return causal underlying spot price for `symbol` at current clock."""
        if self._phase == "open" and field != "open":
            raise LookaheadAccessError(
                f"Cannot read spot '{field}' at {self.current_timestamp} during 'open' phase."
            )
        row = self._spot_lookup.get((self.current_timestamp, symbol))
        if row is not None:
            return float(row[field])
        # Fallback to execution table if spot_df was not passed separately
        erow = self._exec_lookup.get((self.current_timestamp, symbol))
        if erow is not None and "strike_price" not in erow.index:
            return float(erow[field])
        return None

    def get_option_chain(
        self,
        symbol: str | None = None,
        *,
        expiry: str | pd.Timestamp | None = None,
    ) -> pd.DataFrame:
        """Return active option contracts quoted at current clock (blocks H/L/C during open)."""
        rows = self._contracts_by_ts.get(self.current_timestamp, [])
        if not rows:
            return pd.DataFrame()
        filtered = []
        exp_target = pd.Timestamp(expiry).normalize() if expiry is not None else None
        for r in rows:
            if "strike_price" not in r.index or pd.isna(r["strike_price"]):
                continue
            if symbol is not None and str(r[self.symbol_col]) != symbol:
                continue
            if exp_target is not None and "expiry" in r.index:
                if pd.Timestamp(r["expiry"]).normalize() != exp_target:
                    continue
            filtered.append(r)

        if not filtered:
            return pd.DataFrame()
        df = pd.DataFrame(filtered).drop(columns=["_bar_ts"], errors="ignore").reset_index(drop=True)
        if self._phase == "open":
            # Prevent strategy code from seeing bar high/low/close during open phase
            df = df.drop(columns=["high", "low", "close", "volume", "open_interest"], errors="ignore")
        return df

    def get_active_contract_meta(self, symbol: str, contract: str | None = None) -> dict[str, Any]:
        row = (
            self._contracts_lookup.get((self.current_timestamp, contract))
            if contract is not None
            else self._exec_lookup.get((self.current_timestamp, symbol))
        )
        if row is None:
            raise KeyError(
                f"No metadata for symbol='{symbol}', contract='{contract}' at {self.current_timestamp}."
            )
        return {
            "contract": str(row["contract"]),
            "lot_size": int(row.get("lot_size", 1)),
            "tick_size": float(row.get("tick_size", 0.05)),
            "expiry": pd.Timestamp(row["expiry"]).normalize() if ("expiry" in row.index and pd.notna(row["expiry"])) else None,
            "strike_price": float(row["strike_price"]) if ("strike_price" in row.index and pd.notna(row["strike_price"])) else None,
            "option_type": _parse_option_type(row["option_type"]) if "option_type" in row.index else None,
        }

    def get_causal_adv20(self, contract: str) -> float | None:
        return self._adv20_lookup.get((self.current_date, contract))

    def is_bar_circuit_locked(self, contract: str) -> bool:
        """Engine-internal heuristic: detect locked upper/lower circuit bars (O==H==L==C, vol<=0).

        Note: Reads full-bar OHLCV even during 'open' phase as a conservative proxy for
        all-day locked circuits where no realistic fill can occur; strategies cannot call
        this through the public `get_contract_row()` API.
        """
        row = self._contracts_lookup.get((self.current_timestamp, contract))
        if row is None:
            return True
        if "volume" not in row.index:
            return False
        vol = float(row["volume"])
        same_px = (row["open"] == row["high"] == row["low"] == row["close"])
        return bool(same_px and vol <= 0)


# ---------------------------------------------------------------------------
# 2. Cash Accrual (Collateral Yield) & Multi-Leg NSE Margin Models
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class CashAccrualModel:
    """Models daily financing on eligible unencumbered cash & pledged collateral.

    - Long option premiums already debit cash (so buyers do not earn yield on spent premium).
    - Short option premiums are excluded from pledged collateral yield by default
      (`exclude_short_option_proceeds=True`) matching NSE clearing rules.
    """

    annual_rate: float = 0.06
    eligible_pledge_fraction: float = 0.80
    day_count_basis: int = 365
    exclude_short_option_proceeds: bool = True

    def daily_accrual(self, eligible_balance: float, calendar_days: int) -> float:
        if eligible_balance <= 0 or calendar_days <= 0 or self.annual_rate <= 0:
            return 0.0
        earning_base = eligible_balance * self.eligible_pledge_fraction
        return float(earning_base * self.annual_rate * (calendar_days / self.day_count_basis))


@dataclass(frozen=True)
class NSEMarginModel:
    """NSE SPAN + Exposure margin model with hedged option-spread credit."""

    futures_margin_pct: float = 0.20          # ~20% SPAN + ELM on futures notional
    option_short_margin_pct: float = 0.20     # ~20% of underlying notional for naked short option
    hedged_spread_margin_credit: float = 0.65 # 65% margin reduction for matched protective wing
    max_margin_utilization: float = 0.85      # Reserve 15% MTM cash cushion

    def required_margin_single(
        self,
        segment: Segment,
        notional: float,
        *,
        quantity: int = 0,
        underlying_spot: float | None = None,
    ) -> float:
        if segment == Segment.FUTURES:
            return abs(notional) * self.futures_margin_pct
        if segment == Segment.OPTIONS:
            if quantity >= 0:
                # Long options are fully paid upfront -> zero ongoing SPAN margin
                return 0.0
            base_notional = (
                abs(quantity) * float(underlying_spot)
                if (underlying_spot is not None and underlying_spot > 0)
                else abs(notional)
            )
            return base_notional * self.option_short_margin_pct
        return abs(notional)

    @staticmethod
    def _can_hedge_expiry(
        long_exp: pd.Timestamp | None, short_exp: pd.Timestamp | None
    ) -> bool:
        """Return True if a long option expiry can hedge a short option expiry."""
        if long_exp is None or short_exp is None:
            return long_exp is None and short_exp is None
        return _normalize_naive_date(long_exp) >= _normalize_naive_date(short_exp)

    @classmethod
    def _pair_option_group(
        cls,
        group: list[Position],
    ) -> tuple[dict[str, int], dict[str, int]]:
        """Pair short options against long options (longest-dated first, long.expiry >= short.expiry).

        Returns:
            (matched_by_short_contract, remaining_long_by_contract)
        """
        longs = sorted(
            (p for p in group if p.quantity > 0),
            key=lambda p: (
                p.expiry is not None,
                _normalize_naive_date(p.expiry) if p.expiry is not None else pd.Timestamp.min,
                p.contract,
            ),
            reverse=True,
        )
        shorts = sorted(
            (p for p in group if p.quantity < 0),
            key=lambda p: (
                _normalize_naive_date(p.expiry) if p.expiry is not None else pd.Timestamp.max,
                p.contract,
            ),
        )
        remaining_long = {p.contract: p.quantity for p in longs}
        matched_short: dict[str, int] = {}

        for pos in shorts:
            short_qty = abs(pos.quantity)
            matched_qty = 0
            for lp in longs:
                avail = remaining_long[lp.contract]
                if avail <= 0:
                    continue
                if cls._can_hedge_expiry(lp.expiry, pos.expiry):
                    take = min(short_qty - matched_qty, avail)
                    matched_qty += take
                    remaining_long[lp.contract] -= take
                    if matched_qty >= short_qty:
                        break
            matched_short[pos.contract] = matched_qty

        return matched_short, remaining_long

    def unmatched_long_hedge_qty(
        self,
        positions: dict[str, Position],
        symbol: str,
        expiry: pd.Timestamp | None,
        option_type: OptionType | None,
    ) -> int:
        """Return unmatched long option quantity eligible to hedge a short at `expiry`."""
        group = [
            p
            for p in positions.values()
            if p.segment == Segment.OPTIONS
            and p.symbol == symbol
            and p.option_type == option_type
        ]
        _, remaining_long = self._pair_option_group(group)
        pos_by_contract = {p.contract: p for p in group}
        return sum(
            qty
            for c_key, qty in remaining_long.items()
            if qty > 0 and self._can_hedge_expiry(pos_by_contract[c_key].expiry, expiry)
        )

    def compute_portfolio_margins(
        self,
        positions: dict[str, Position],
        spot_by_symbol: dict[str, float],
    ) -> dict[str, float]:
        """Compute per-contract margin blocked, crediting matched option spreads.

        Pairs short options with long options sharing `(symbol, option_type)` where
        `long.expiry >= short.expiry` (longest-dated first), so vertical, calendar,
        and diagonal spreads receive realistic SPAN relief without double-counting.
        """
        margins: dict[str, float] = {}
        opt_groups: dict[tuple[str, OptionType | None], list[Position]] = {}

        for c_key, pos in positions.items():
            if pos.segment == Segment.OPTIONS:
                opt_groups.setdefault((pos.symbol, pos.option_type), []).append(pos)
            else:
                margins[c_key] = self.required_margin_single(
                    pos.segment, pos.gross_notional, quantity=pos.quantity
                )

        for (sym, _otype), group in opt_groups.items():
            spot = spot_by_symbol.get(sym)
            matched_short, _ = self._pair_option_group(group)

            for pos in group:
                if pos.quantity >= 0:
                    margins[pos.contract] = 0.0
                    continue
                short_qty = abs(pos.quantity)
                matched_qty = matched_short.get(pos.contract, 0)
                naked_qty = short_qty - matched_qty

                ref_px = (
                    float(spot)
                    if (spot is not None and spot > 0)
                    else float(pos.strike_price or pos.last_mark_price)
                )
                naked_margin = naked_qty * ref_px * self.option_short_margin_pct
                hedged_margin = (
                    matched_qty
                    * ref_px
                    * self.option_short_margin_pct
                    * (1.0 - self.hedged_spread_margin_credit)
                )
                margins[pos.contract] = float(naked_margin + hedged_margin)

        return margins


# ---------------------------------------------------------------------------
# 3. Contract-Keyed Positions, Protective Orders, Intents & Trade Ledger
# ---------------------------------------------------------------------------

@dataclass
class Position:
    symbol: str
    contract: str
    segment: Segment
    quantity: int            # Positive = long, negative = short
    lot_size: int
    avg_entry_price: float
    last_mark_price: float
    margin_blocked: float = 0.0
    expiry: pd.Timestamp | None = None
    strike_price: float | None = None
    option_type: OptionType | None = None
    tick_size: float = 0.05
    is_stock_option: bool = False

    @property
    def lots(self) -> int:
        return abs(self.quantity) // max(1, self.lot_size)

    @property
    def market_value(self) -> float:
        return float(self.quantity * self.last_mark_price)

    @property
    def gross_notional(self) -> float:
        return float(abs(self.quantity) * self.last_mark_price)


@dataclass
class ProtectiveOrder:
    """Bar-level Stop-Loss, Take-Profit, or Trailing-Stop attached to a contract.

    Evaluated conservatively on every bar's [open, high, low, close]:
    - Gap-through open fills at `bar_open` (never better than market).
    - Worst-case tie-breaker: if both stop-loss and take-profit lie within
      the same bar's [low, high], stop-loss triggers first.
    """

    contract: str
    stop_loss_price: float | None = None
    take_profit_price: float | None = None
    trailing_stop_pct: float | None = None  # e.g., 0.25 = 25% adverse move from best mark
    best_favorable_price: float | None = None
    reason_sl: str = "stop_loss"
    reason_tp: str = "take_profit"
    reason_trail: str = "trailing_stop"


@dataclass(frozen=True)
class OrderIntent:
    signal_timestamp: pd.Timestamp
    symbol: str
    segment: Segment
    target_weight: float | None = None
    explicit_side: Side | None = None
    explicit_quantity: int | None = None
    explicit_contract: str | None = None
    explicit_lot_size: int | None = None
    expiry: pd.Timestamp | None = None
    strike_price: float | None = None
    option_type: OptionType | None = None
    is_stock_option: bool = False
    protective_order: ProtectiveOrder | None = None
    reason: str = "rebalance"
    execution_style: ExecutionStyle | None = None
    atomic_group: str | None = None


@dataclass(frozen=True)
class LedgerEntry:
    signal_timestamp: pd.Timestamp
    fill_timestamp: pd.Timestamp
    symbol: str
    contract: str
    segment: Segment
    side: Side
    quantity: int
    lots: int
    lot_size: int
    raw_price: float
    effective_fill_price: float
    notional: float
    brokerage: float
    exchange_txn: float
    sebi_fee: float
    stt: float
    stamp_duty: float
    dp_charge: float
    gst: float
    slippage: float
    statutory_and_brokerage: float
    total_cost: float
    realized_gross_pnl: float
    reason: str


class TradeLedger:
    """Append-only execution ledger supporting rupee-level P&L attribution."""

    def __init__(self) -> None:
        self.entries: list[LedgerEntry] = []

    def append(self, entry: LedgerEntry) -> None:
        self.entries.append(entry)

    record = append

    def to_dataframe(self) -> pd.DataFrame:
        if not self.entries:
            return pd.DataFrame(
                columns=[
                    "signal_timestamp", "fill_timestamp", "symbol", "contract",
                    "segment", "side", "quantity", "lots", "lot_size",
                    "raw_price", "effective_fill_price", "notional",
                    "brokerage", "exchange_txn", "sebi_fee", "stt",
                    "stamp_duty", "dp_charge", "gst", "slippage",
                    "statutory_and_brokerage", "total_cost",
                    "realized_gross_pnl", "reason",
                ]
            )
        return pd.DataFrame(
            [
                {
                    "signal_timestamp": e.signal_timestamp,
                    "fill_timestamp": e.fill_timestamp,
                    "symbol": e.symbol,
                    "contract": e.contract,
                    "segment": e.segment.value,
                    "side": e.side.value,
                    "quantity": e.quantity,
                    "lots": e.lots,
                    "lot_size": e.lot_size,
                    "raw_price": e.raw_price,
                    "effective_fill_price": e.effective_fill_price,
                    "notional": e.notional,
                    "brokerage": e.brokerage,
                    "exchange_txn": e.exchange_txn,
                    "sebi_fee": e.sebi_fee,
                    "stt": e.stt,
                    "stamp_duty": e.stamp_duty,
                    "dp_charge": e.dp_charge,
                    "gst": e.gst,
                    "slippage": e.slippage,
                    "statutory_and_brokerage": e.statutory_and_brokerage,
                    "total_cost": e.total_cost,
                    "realized_gross_pnl": e.realized_gross_pnl,
                    "reason": e.reason,
                }
                for e in self.entries
            ]
        )


class PortfolioState:
    """Contract-keyed portfolio state supporting cash equities, futures, and multi-leg options."""

    def __init__(self, initial_capital: float, margin_model: NSEMarginModel) -> None:
        if initial_capital <= 0:
            raise ValueError("initial_capital must be > 0.")
        self.initial_capital = float(initial_capital)
        self.cash = float(initial_capital)
        self.margin_model = margin_model
        # Keyed strictly by `contract` (`instrument_key`) to support multi-leg books
        self.positions: dict[str, Position] = {}
        self.protective_orders: dict[str, ProtectiveOrder] = {}

        self.peak_equity = float(initial_capital)
        self.cumulative_cash_accrual = 0.0
        self.cumulative_dividends = 0.0
        self.cumulative_gross_pnl = 0.0
        self.cumulative_statutory_and_brokerage = 0.0
        self.cumulative_slippage = 0.0

    def positions_for_symbol(self, symbol: str) -> list[Position]:
        return [p for p in self.positions.values() if p.symbol == symbol]

    @property
    def holdings_value(self) -> float:
        """Net mark-to-market value of funded equities and long/short options.

        Futures settle MTM directly into cash, so their holdings_value is 0.
        Short options carry negative market_value (liability), offsetting the
        collected premium sitting in cash.
        """
        return sum(
            p.market_value for p in self.positions.values() if p.segment != Segment.FUTURES
        )

    @property
    def equity_holdings_value(self) -> float:
        """Backwards-compatible alias for `holdings_value`."""
        return self.holdings_value

    @property
    def total_equity(self) -> float:
        return self.cash + self.holdings_value

    @property
    def total_margin_blocked(self) -> float:
        return sum(p.margin_blocked for p in self.positions.values())

    @property
    def margin_utilization(self) -> float:
        eq = self.total_equity
        return self.total_margin_blocked / eq if eq > 0 else 1.0

    @property
    def current_drawdown(self) -> float:
        eq = self.total_equity
        if self.peak_equity <= 0:
            return 0.0
        return (eq / self.peak_equity) - 1.0

    @property
    def short_option_credit_liability(self) -> float:
        """Current mark liability of open short options (excluded from collateral yield)."""
        return sum(
            abs(p.market_value)
            for p in self.positions.values()
            if p.segment == Segment.OPTIONS and p.quantity < 0
        )

    def update_peak(self) -> None:
        eq = self.total_equity
        self.peak_equity = max(self.peak_equity, eq)

    def recompute_margins(self, data_handler: ClockGatedDataHandler, field: Literal["open", "close"]) -> None:
        spot_map: dict[str, float] = {}
        for pos in self.positions.values():
            if pos.symbol not in spot_map:
                sp = data_handler.get_spot_price(pos.symbol, field)
                if sp is not None:
                    spot_map[pos.symbol] = sp
        margins = self.margin_model.compute_portfolio_margins(self.positions, spot_map)
        for c_key, m_val in margins.items():
            if c_key in self.positions:
                self.positions[c_key].margin_blocked = m_val

    def mark_to_market(self, data_handler: ClockGatedDataHandler) -> float:
        """Mark all open positions to bar close; settle futures MTM into cash."""
        daily_gross_pnl = 0.0
        for c_key, pos in self.positions.items():
            try:
                close_px = data_handler.get_contract_price(c_key, "close")
            except KeyError:
                if pos.segment == Segment.OPTIONS:
                    close_px = pos.last_mark_price
                else:
                    try:
                        close_px = data_handler.get_execution_price(pos.symbol, "close")
                    except KeyError:
                        close_px = pos.last_mark_price

            delta = (close_px - pos.last_mark_price) * pos.quantity
            daily_gross_pnl += delta
            if pos.segment == Segment.FUTURES:
                self.cash += delta
            pos.last_mark_price = close_px

        self.cumulative_gross_pnl += daily_gross_pnl
        self.recompute_margins(data_handler, "close")
        self.update_peak()
        return daily_gross_pnl


# ---------------------------------------------------------------------------
# 4. Declarative Trigger & Action Interfaces (GS Quant Pattern)
# ---------------------------------------------------------------------------

class Action(ABC):
    """Generates causal OrderIntents when its parent Trigger fires."""

    @abstractmethod
    def generate_orders(
        self,
        ts: pd.Timestamp,
        data_handler: ClockGatedDataHandler,
        portfolio: PortfolioState,
    ) -> list[OrderIntent]:
        ...


class Trigger(ABC):
    """Evaluates whether attached Actions should fire at the current clock."""

    def __init__(self, actions: list[Action]) -> None:
        self.actions = actions

    @abstractmethod
    def triggered(
        self,
        ts: pd.Timestamp,
        data_handler: ClockGatedDataHandler,
        portfolio: PortfolioState,
    ) -> bool:
        ...


class PeriodicTrigger(Trigger):
    """Fires every N bars or on calendar boundaries (daily/weekly/monthly)."""

    def __init__(
        self,
        cadence: Literal["daily", "weekly", "monthly"] | int,
        actions: list[Action],
    ) -> None:
        super().__init__(actions)
        self.cadence = cadence
        self._bar_count = 0
        self._last_period: tuple[int, ...] | None = None

    def reset(self) -> None:
        self._bar_count = 0
        self._last_period = None

    def triggered(
        self,
        ts: pd.Timestamp,
        data_handler: ClockGatedDataHandler,
        portfolio: PortfolioState,
    ) -> bool:
        self._bar_count += 1
        if isinstance(self.cadence, int):
            return (self._bar_count - 1) % self.cadence == 0
        if self.cadence == "daily":
            period: tuple[int, ...] = (ts.year, ts.month, ts.day)
        elif self.cadence == "weekly":
            iso = ts.isocalendar()
            period = (int(iso.year), int(iso.week))
        elif self.cadence == "monthly":
            period = (ts.year, ts.month)
        else:
            raise ValueError(f"Unsupported cadence: {self.cadence}")

        if self._last_period is None or period != self._last_period:
            self._last_period = period
            return True
        return False


class MarketConditionTrigger(Trigger):
    """Fires when a user-defined causal market/signal predicate evaluates True."""

    def __init__(
        self,
        predicate: Callable[[pd.Timestamp, ClockGatedDataHandler, PortfolioState], bool],
        actions: list[Action],
    ) -> None:
        super().__init__(actions)
        self.predicate = predicate

    def triggered(
        self,
        ts: pd.Timestamp,
        data_handler: ClockGatedDataHandler,
        portfolio: PortfolioState,
    ) -> bool:
        return bool(self.predicate(ts, data_handler, portfolio))


class RiskTrigger(Trigger):
    """Fires on portfolio drawdown or margin-utilization breaches."""

    def __init__(
        self,
        actions: list[Action],
        *,
        max_drawdown: float | None = None,
        max_margin_utilization: float | None = None,
    ) -> None:
        super().__init__(actions)
        if max_drawdown is not None and max_drawdown > 0:
            max_drawdown = -abs(max_drawdown)
        self.max_drawdown = max_drawdown
        self.max_margin_utilization = max_margin_utilization

    def triggered(
        self,
        ts: pd.Timestamp,
        data_handler: ClockGatedDataHandler,
        portfolio: PortfolioState,
    ) -> bool:
        if self.max_drawdown is not None and portfolio.current_drawdown <= self.max_drawdown:
            return True
        if (
            self.max_margin_utilization is not None
            and portfolio.margin_utilization >= self.max_margin_utilization
        ):
            return True
        return False


class RebalanceTargetWeightsAction(Action):
    """Calls a causal `weight_fn(ts, data_handler, portfolio) -> dict[symbol, weight]`."""

    def __init__(
        self,
        weight_fn: Callable[[pd.Timestamp, ClockGatedDataHandler, PortfolioState], dict[str, float]],
        *,
        segment: Segment = Segment.EQ_DELIVERY,
        reason: str = "rebalance",
    ) -> None:
        self.weight_fn = weight_fn
        self.segment = segment
        self.reason = reason

    def generate_orders(
        self,
        ts: pd.Timestamp,
        data_handler: ClockGatedDataHandler,
        portfolio: PortfolioState,
    ) -> list[OrderIntent]:
        target_weights = self.weight_fn(ts, data_handler, portfolio) or {}
        sig_ts = ts if data_handler.is_intraday else (ts + pd.Timedelta(hours=15, minutes=30))

        held_syms = {p.symbol for p in portfolio.positions.values() if p.segment != Segment.OPTIONS}
        all_syms = sorted(set(target_weights.keys()) | held_syms)
        orders: list[OrderIntent] = []
        for sym in all_syms:
            w = float(target_weights.get(sym, 0.0))
            existing_for_sym = [p for p in portfolio.positions_for_symbol(sym) if p.segment != Segment.OPTIONS]
            seg = existing_for_sym[0].segment if existing_for_sym else self.segment
            exp_contract = existing_for_sym[0].contract if (w == 0.0 and existing_for_sym) else None
            orders.append(
                OrderIntent(
                    signal_timestamp=sig_ts,
                    symbol=sym,
                    segment=seg,
                    target_weight=w,
                    explicit_contract=exp_contract,
                    reason=self.reason,
                )
            )
        return orders


class MultiLegOptionOrderAction(Action):
    """Calls a causal `legs_fn(ts, data_handler, portfolio) -> list[OrderIntent]` for options."""

    def __init__(
        self,
        legs_fn: Callable[[pd.Timestamp, ClockGatedDataHandler, PortfolioState], list[OrderIntent]],
    ) -> None:
        self.legs_fn = legs_fn

    def generate_orders(
        self,
        ts: pd.Timestamp,
        data_handler: ClockGatedDataHandler,
        portfolio: PortfolioState,
    ) -> list[OrderIntent]:
        return list(self.legs_fn(ts, data_handler, portfolio) or [])


class FlattenAllAction(Action):
    """Liquidates all open contracts (equities, futures, and option legs) at next open."""

    def __init__(self, reason: str = "risk_flatten") -> None:
        self.reason = reason

    def generate_orders(
        self,
        ts: pd.Timestamp,
        data_handler: ClockGatedDataHandler,
        portfolio: PortfolioState,
    ) -> list[OrderIntent]:
        sig_ts = ts if data_handler.is_intraday else (ts + pd.Timedelta(hours=15, minutes=30))
        orders: list[OrderIntent] = []
        for c_key, pos in portfolio.positions.items():
            close_side = Side.SELL if pos.quantity > 0 else Side.BUY
            orders.append(
                OrderIntent(
                    signal_timestamp=sig_ts,
                    symbol=pos.symbol,
                    segment=pos.segment,
                    explicit_side=close_side,
                    explicit_quantity=abs(pos.quantity),
                    explicit_contract=c_key,
                    explicit_lot_size=pos.lot_size,
                    expiry=pos.expiry,
                    strike_price=pos.strike_price,
                    option_type=pos.option_type,
                    is_stock_option=pos.is_stock_option,
                    reason=self.reason,
                )
            )
        return orders


@dataclass
class Strategy:
    """Declarative multi-asset strategy decoupled from the execution engine."""

    name: str
    triggers: list[Trigger]
    initial_capital: float = 1_000_000.0
    cost_calculator: NSECostCalculator = field(
        default_factory=lambda: NSECostCalculator(
            regime=CostRegime.CURRENT_2026, default_slippage_bps=3.0
        )
    )
    cash_accrual_model: CashAccrualModel = field(default_factory=lambda: CashAccrualModel(0.06))
    margin_model: NSEMarginModel = field(default_factory=NSEMarginModel)
    scheduled_rolls: dict[str, list[RollEvent]] = field(default_factory=dict)
    rebalance_notional_on_lot_change: bool = True
    # Milestone 3.3 options & liquidity configuration
    option_expiry_mode: Literal["square_off", "hold_to_expiry"] = "square_off"
    expiry_square_off_time: str = "15:20"  # HH:MM IST for intraday option expiry square-off
    allow_stock_option_expiry_hold: bool = False
    defer_circuit_locked_fills: bool = True
    max_adv_participation: float | None = None  # e.g., 0.01 caps order at 1% of trailing ADV_20
    corporate_actions: Any = None  # CorporateActionLedger or Sequence[CorporateActionRecord]


# ---------------------------------------------------------------------------
# 5. Backtest Result & Tearsheet Metrics
# ---------------------------------------------------------------------------

@dataclass
class BacktestResult:
    strategy_name: str
    engine_name: str
    equity_curve: pd.DataFrame
    ledger: pd.DataFrame
    reconciliation: dict[str, float]
    deferred_circuit_orders: int = 0
    adv_capped_orders: int = 0
    expiry_square_off_fallbacks: int = 0
    stats_counters: dict[str, int] = field(default_factory=dict)

    def summary_metrics(self, risk_free_rate: float = 0.065) -> dict[str, float]:
        # Compute daily end-of-day equity curve for standard annualized Sharpe/CAGR
        ec = self.equity_curve.copy()
        if ec.empty:
            return {}
        if "date" in ec.columns:
            daily_eq = ec.groupby("date", sort=True)["equity"].last().astype(float)
        else:
            daily_eq = ec["equity"].astype(float)
        if len(daily_eq) < 2:
            return {
                "total_return_pct": float(((daily_eq.iloc[-1] / daily_eq.iloc[0]) - 1.0) * 100.0) if len(daily_eq) else 0.0,
                "total_trades": len(self.ledger),
                "total_cost_inr": self.reconciliation["total_friction_inr"],
                "cash_accrual_inr": self.reconciliation["cash_accrual_inr"],
                "reconciliation_gap_inr": self.reconciliation["reconciliation_gap_inr"],
            }

        daily_ret = daily_eq.pct_change().dropna()
        n_days = len(daily_ret)
        years = max(n_days / 252.0, 1e-6)
        total_ret = (daily_eq.iloc[-1] / daily_eq.iloc[0]) - 1.0
        cagr = (
            (daily_eq.iloc[-1] / daily_eq.iloc[0]) ** (1.0 / years) - 1.0
            if daily_eq.iloc[-1] > 0
            else -1.0
        )
        ann_vol = float(daily_ret.std(ddof=1) * np.sqrt(252.0)) if n_days > 1 else 0.0

        rf_daily = risk_free_rate / 252.0
        excess = daily_ret - rf_daily
        sharpe = (
            float((excess.mean() / daily_ret.std(ddof=1)) * np.sqrt(252.0))
            if ann_vol > 0
            else 0.0
        )

        downside_diff = np.minimum(0.0, daily_ret.to_numpy(dtype="float64") - rf_daily)
        downside_var = float(np.mean(downside_diff ** 2)) if n_days > 0 else 0.0
        downside_vol = float(np.sqrt(downside_var) * np.sqrt(252.0)) if downside_var > 0 else 0.0
        sortino = float((cagr - risk_free_rate) / downside_vol) if downside_vol > 0 else 0.0

        running_max = daily_eq.cummax()
        dd = (daily_eq / running_max) - 1.0
        max_dd = float(dd.min())
        calmar = float(cagr / abs(max_dd)) if max_dd < 0 else 0.0

        total_notional = float(self.ledger["notional"].sum()) if not self.ledger.empty else 0.0
        avg_equity = float(daily_eq.mean())
        ann_one_way_turnover = (total_notional / (2.0 * avg_equity)) / years if avg_equity > 0 else 0.0
        roll_trades = (
            int(self.ledger["reason"].astype(str).str.startswith("roll_").sum())
            if not self.ledger.empty
            else 0
        )

        return {
            "total_return_pct": total_ret * 100.0,
            "cagr_pct": cagr * 100.0,
            "ann_vol_pct": ann_vol * 100.0,
            "sharpe": sharpe,
            "sortino": sortino,
            "calmar": calmar,
            "max_drawdown_pct": max_dd * 100.0,
            "total_trades": len(self.ledger),
            "roll_legs": roll_trades,
            "ann_one_way_turnover": ann_one_way_turnover,
            "total_cost_inr": self.reconciliation["total_friction_inr"],
            "cash_accrual_inr": self.reconciliation["cash_accrual_inr"],
            "reconciliation_gap_inr": self.reconciliation["reconciliation_gap_inr"],
            "deferred_circuit_orders": int(self.deferred_circuit_orders),
            "adv_capped_orders": int(self.adv_capped_orders),
        }


# ---------------------------------------------------------------------------
# 6. Dual Engines: EventDrivenEngine (Production) & ScreeningEngine (Fast)
# ---------------------------------------------------------------------------

class BaseBacktestEngine(ABC):
    @abstractmethod
    def run(
        self,
        strategy: Strategy,
        data_handler: ClockGatedDataHandler,
        *,
        start_date: str | pd.Timestamp | None = None,
        end_date: str | pd.Timestamp | None = None,
    ) -> BacktestResult:
        ...


class EventDrivenEngine(BaseBacktestEngine):
    """Strict causal bar-open fill engine supporting equities, futures, and multi-leg options."""

    def run(
        self,
        strategy: Strategy,
        data_handler: ClockGatedDataHandler,
        *,
        start_date: str | pd.Timestamp | None = None,
        end_date: str | pd.Timestamp | None = None,
    ) -> BacktestResult:
        data_handler.reset_clock()
        for trig in strategy.triggers:
            if hasattr(trig, "reset"):
                trig.reset()

        timestamps = data_handler.calendar
        if start_date is not None:
            s_dt = pd.Timestamp(start_date)
            timestamps = [t for t in timestamps if t >= s_dt]
        if end_date is not None:
            e_dt = pd.Timestamp(end_date)
            timestamps = [t for t in timestamps if t <= e_dt]
        if not timestamps:
            raise ValueError("No trading bars found in requested range.")
        if not timestamps:
            raise ValueError("No trading bars found in requested range.")

        # Index scheduled futures rolls by (roll_date, symbol)
        roll_map: dict[tuple[pd.Timestamp, str], RollEvent] = {}
        for sym, events in strategy.scheduled_rolls.items():
            for ev in events:
                roll_map[(pd.Timestamp(ev.roll_date).normalize(), sym)] = ev

        sq_hh, sq_mm = (int(x) for x in strategy.expiry_square_off_time.split(":"))
        sq_cutoff_time = dt_time(sq_hh, sq_mm)

        # Determine the final bar timestamp of each trading date (for EOD cash accrual & expiry settlement)
        last_bar_of_date: dict[pd.Timestamp, pd.Timestamp] = {}
        for ts in timestamps:
            last_bar_of_date[ts.normalize()] = ts

        portfolio = PortfolioState(strategy.initial_capital, strategy.margin_model)
        ledger = TradeLedger()
        pending_orders: list[OrderIntent] = []
        equity_rows: list[dict[str, Any]] = []

        prev_accrual_date: pd.Timestamp | None = None
        stats_counters = {
            "deferred_circuit": 0,
            "adv_capped": 0,
            "expiry_square_off_fallbacks": 0,
        }

        for ts in timestamps:
            bar_date = ts.normalize()
            is_last_bar_today = (ts == last_bar_of_date[bar_date])

            # --- PHASE 1: BAR OPEN (Execute scheduled rolls & queued orders from prior bar close) ---
            data_handler.set_clock(ts, "open")
            fill_ts = ts if data_handler.is_intraday else (ts + pd.Timedelta(hours=9, minutes=15))

            # 1a. Process corporate actions on ex-date open (cash dividends on held delivery equities)
            if strategy.corporate_actions is not None:
                ca_ledger = strategy.corporate_actions
                records = ca_ledger.records if hasattr(ca_ledger, "records") else ca_ledger
                for act in records:
                    act_type = getattr(act, "action_type", None)
                    atype_val = act_type.value if hasattr(act_type, "value") else str(act_type).lower()
                    ex_raw = getattr(act, "ex_date", None)
                    if (
                        atype_val == "dividend"
                        and ex_raw is not None
                        and _normalize_naive_date(ex_raw) == bar_date
                        and getattr(act, "cash_amount", 0.0) > 0
                    ):
                        sym = act.symbol
                        for c_key, pos in list(portfolio.positions.items()):
                            if pos.symbol == sym and pos.segment == Segment.EQ_DELIVERY and pos.quantity > 0:
                                div_cash = float(pos.quantity * act.cash_amount)
                                portfolio.cash += div_cash
                                portfolio.cumulative_dividends += div_cash
                                ledger.append(
                                    LedgerEntry(
                                        signal_timestamp=fill_ts,
                                        fill_timestamp=fill_ts,
                                        symbol=sym,
                                        contract=pos.contract,
                                        segment=Segment.EQ_DELIVERY,
                                        side=Side.BUY,
                                        quantity=pos.quantity,
                                        lots=pos.quantity,
                                        lot_size=1,
                                        raw_price=act.cash_amount,
                                        effective_fill_price=act.cash_amount,
                                        notional=div_cash,
                                        brokerage=0.0,
                                        exchange_txn=0.0,
                                        sebi_fee=0.0,
                                        stt=0.0,
                                        stamp_duty=0.0,
                                        dp_charge=0.0,
                                        gst=0.0,
                                        slippage=0.0,
                                        statutory_and_brokerage=0.0,
                                        total_cost=0.0,
                                        realized_gross_pnl=0.0,
                                        reason="dividend_credit",
                                    )
                                )

            # 1b. Execute scheduled futures rolls on roll_date open
            for c_key in list(portfolio.positions.keys()):
                pos = portfolio.positions.get(c_key)
                if pos is None or pos.segment != Segment.FUTURES:
                    continue
                ev = roll_map.get((bar_date, pos.symbol))
                if ev is not None and pos.contract == ev.old_contract:
                    self._execute_roll(
                        ts=ts,
                        fill_ts=fill_ts,
                        old_contract_key=c_key,
                        roll_event=ev,
                        portfolio=portfolio,
                        ledger=ledger,
                        strategy=strategy,
                    )

            # 1b. Execute pending orders queued at prior bar close
            if pending_orders:
                deferred = self._execute_pending_orders(
                    fill_ts=fill_ts,
                    orders=pending_orders,
                    data_handler=data_handler,
                    portfolio=portfolio,
                    ledger=ledger,
                    strategy=strategy,
                    stats_counters=stats_counters,
                )
                pending_orders = deferred

            # --- PHASE 2: BAR CLOSE (Protective SL/TP, Option Expiry, MTM, Accrual, Triggers) ---
            data_handler.set_clock(ts, "close")
            close_ts = ts if data_handler.is_intraday else (ts + pd.Timedelta(hours=15, minutes=30))

            # 2a. Evaluate OHLC protective orders (SL / TP / Trailing Stop) conservatively
            self._evaluate_protective_orders(
                bar_ts=close_ts,
                data_handler=data_handler,
                portfolio=portfolio,
                ledger=ledger,
                strategy=strategy,
            )

            # 2b. Handle expiring option contracts on expiry day
            self._handle_option_expiries(
                ts=ts,
                bar_date=bar_date,
                close_ts=close_ts,
                is_last_bar_today=is_last_bar_today,
                sq_cutoff_time=sq_cutoff_time,
                data_handler=data_handler,
                portfolio=portfolio,
                ledger=ledger,
                strategy=strategy,
                stats_counters=stats_counters,
            )

            # 2c. Mark remaining positions to close
            bar_gross_pnl = portfolio.mark_to_market(data_handler)

            # 2d. Accrue collateral yield once per trading day (at final bar of session)
            accrual = 0.0
            if is_last_bar_today:
                cal_days = (bar_date - prev_accrual_date).days if prev_accrual_date is not None else 0
                eligible_cash = portfolio.cash
                if strategy.cash_accrual_model.exclude_short_option_proceeds:
                    eligible_cash = max(0.0, portfolio.cash - portfolio.short_option_credit_liability)
                accrual = strategy.cash_accrual_model.daily_accrual(eligible_cash, cal_days)
                portfolio.cash += accrual
                portfolio.cumulative_cash_accrual += accrual
                portfolio.update_peak()
                prev_accrual_date = bar_date

            equity_rows.append(
                {
                    "timestamp": ts,
                    "date": bar_date,
                    "equity": portfolio.total_equity,
                    "cash": portfolio.cash,
                    "holdings_value": portfolio.holdings_value,
                    "margin_blocked": portfolio.total_margin_blocked,
                    "margin_utilization": portfolio.margin_utilization,
                    "daily_gross_pnl": bar_gross_pnl,
                    "daily_accrual": accrual,
                    "drawdown": portfolio.current_drawdown,
                    "num_positions": len(portfolio.positions),
                }
            )

            # 2e. Evaluate triggers strictly at close -> queue intents for next bar open
            for trig in strategy.triggers:
                if trig.triggered(ts, data_handler, portfolio):
                    for action in trig.actions:
                        pending_orders.extend(action.generate_orders(ts, data_handler, portfolio))

        eq_df = pd.DataFrame(equity_rows)
        ledger_df = ledger.to_dataframe()
        expected_equity = (
            strategy.initial_capital
            + portfolio.cumulative_gross_pnl
            + portfolio.cumulative_cash_accrual
            + portfolio.cumulative_dividends
            - portfolio.cumulative_statutory_and_brokerage
            - portfolio.cumulative_slippage
        )
        reconciliation = {
            "initial_capital_inr": strategy.initial_capital,
            "ending_equity_inr": portfolio.total_equity,
            "gross_trading_pnl_inr": portfolio.cumulative_gross_pnl,
            "cash_accrual_inr": portfolio.cumulative_cash_accrual,
            "dividends_received_inr": portfolio.cumulative_dividends,
            "statutory_and_brokerage_inr": portfolio.cumulative_statutory_and_brokerage,
            "slippage_inr": portfolio.cumulative_slippage,
            "total_friction_inr": (
                portfolio.cumulative_statutory_and_brokerage + portfolio.cumulative_slippage
            ),
            "expected_equity_inr": expected_equity,
            "reconciliation_gap_inr": portfolio.total_equity - expected_equity,
        }

        return BacktestResult(
            strategy_name=strategy.name,
            engine_name="EventDrivenEngine",
            equity_curve=eq_df,
            ledger=ledger_df,
            reconciliation=reconciliation,
            deferred_circuit_orders=stats_counters["deferred_circuit"],
            adv_capped_orders=stats_counters["adv_capped"],
            expiry_square_off_fallbacks=stats_counters["expiry_square_off_fallbacks"],
            stats_counters=dict(stats_counters),
        )

    def _evaluate_protective_orders(
        self,
        *,
        bar_ts: pd.Timestamp,
        data_handler: ClockGatedDataHandler,
        portfolio: PortfolioState,
        ledger: TradeLedger,
        strategy: Strategy,
        stats_counters: dict[str, int] | None = None,
    ) -> None:
        """Check Stop-Loss, Take-Profit, and Trailing-Stop against current bar OHLC."""
        for c_key in list(portfolio.protective_orders.keys()):
            pos = portfolio.positions.get(c_key)
            if pos is None:
                portfolio.protective_orders.pop(c_key, None)
                continue
            po = portfolio.protective_orders[c_key]
            row = data_handler.get_contract_row(c_key)
            if row is None:
                continue

            bar_o = float(row["open"])
            bar_h = float(row["high"])
            bar_l = float(row["low"])
            bar_c = float(row["close"])
            is_long = pos.quantity > 0

            # Effective stop level combining static stop_loss_price and causal trailing stop
            eff_sl = po.stop_loss_price
            sl_reason = po.reason_sl
            if po.trailing_stop_pct is not None and po.best_favorable_price is not None:
                trail_lvl = (
                    po.best_favorable_price * (1.0 - po.trailing_stop_pct)
                    if is_long
                    else po.best_favorable_price * (1.0 + po.trailing_stop_pct)
                )
                if eff_sl is None or (is_long and trail_lvl > eff_sl) or (not is_long and trail_lvl < eff_sl):
                    eff_sl = trail_lvl
                    sl_reason = po.reason_trail

            sl_hit = False
            sl_fill_px = 0.0
            if eff_sl is not None:
                if is_long:
                    if bar_o <= eff_sl:
                        sl_hit, sl_fill_px = True, bar_o
                    elif bar_l <= eff_sl:
                        sl_hit, sl_fill_px = True, eff_sl
                else:
                    if bar_o >= eff_sl:
                        sl_hit, sl_fill_px = True, bar_o
                    elif bar_h >= eff_sl:
                        sl_hit, sl_fill_px = True, eff_sl

            tp_hit = False
            tp_fill_px = 0.0
            if po.take_profit_price is not None:
                tp = po.take_profit_price
                if is_long:
                    if bar_o >= tp:
                        tp_hit, tp_fill_px = True, bar_o
                    elif bar_h >= tp:
                        tp_hit, tp_fill_px = True, tp
                else:
                    if bar_o <= tp:
                        tp_hit, tp_fill_px = True, bar_o
                    elif bar_l <= tp:
                        tp_hit, tp_fill_px = True, tp

            # Conservative worst-case tie-breaker: if both SL and TP hit in same bar, SL wins!
            if sl_hit:
                close_side = Side.SELL if is_long else Side.BUY
                spot_px = data_handler.get_spot_price(pos.symbol, "close")
                self._apply_trade(
                    signal_timestamp=bar_ts - pd.Timedelta(seconds=1),
                    fill_timestamp=bar_ts,
                    symbol=pos.symbol,
                    contract=c_key,
                    segment=pos.segment,
                    side=close_side,
                    quantity=abs(pos.quantity),
                    lot_size=pos.lot_size,
                    raw_price=max(pos.tick_size, sl_fill_px),
                    reason=sl_reason,
                    portfolio=portfolio,
                    ledger=ledger,
                    cost_calc=strategy.cost_calculator,
                    spot_price=spot_px,
                    expiry=pos.expiry,
                    strike_price=pos.strike_price,
                    option_type=pos.option_type,
                    tick_size=pos.tick_size,
                    is_stock_option=pos.is_stock_option,
                )
                portfolio.protective_orders.pop(c_key, None)
                continue

            if tp_hit:
                close_side = Side.SELL if is_long else Side.BUY
                spot_px = data_handler.get_spot_price(pos.symbol, "close")
                self._apply_trade(
                    signal_timestamp=bar_ts - pd.Timedelta(seconds=1),
                    fill_timestamp=bar_ts,
                    symbol=pos.symbol,
                    contract=c_key,
                    segment=pos.segment,
                    side=close_side,
                    quantity=abs(pos.quantity),
                    lot_size=pos.lot_size,
                    raw_price=max(pos.tick_size, tp_fill_px),
                    reason=po.reason_tp,
                    portfolio=portfolio,
                    ledger=ledger,
                    cost_calc=strategy.cost_calculator,
                    spot_price=spot_px,
                    expiry=pos.expiry,
                    strike_price=pos.strike_price,
                    option_type=pos.option_type,
                    tick_size=pos.tick_size,
                    is_stock_option=pos.is_stock_option,
                )
                portfolio.protective_orders.pop(c_key, None)
                continue

            # Update causal trailing watermark at bar close for the NEXT bar
            if po.trailing_stop_pct is not None:
                if po.best_favorable_price is None:
                    po.best_favorable_price = bar_c
                elif is_long:
                    po.best_favorable_price = max(po.best_favorable_price, bar_h)
                else:
                    po.best_favorable_price = min(po.best_favorable_price, bar_l)

    def _handle_option_expiries(
        self,
        *,
        ts: pd.Timestamp,
        bar_date: pd.Timestamp,
        close_ts: pd.Timestamp,
        is_last_bar_today: bool,
        sq_cutoff_time: dt_time,
        data_handler: ClockGatedDataHandler,
        portfolio: PortfolioState,
        ledger: TradeLedger,
        strategy: Strategy,
        stats_counters: dict[str, int] | None = None,
    ) -> None:
        """Execute square-off or expiry settlement for options reaching expiry date."""
        for c_key in list(portfolio.positions.keys()):
            pos = portfolio.positions.get(c_key)
            if pos is None or pos.segment != Segment.OPTIONS or pos.expiry is None:
                continue
            if bar_date < _normalize_naive_date(pos.expiry):
                continue

            mode = strategy.option_expiry_mode
            if pos.is_stock_option and mode == "hold_to_expiry" and not strategy.allow_stock_option_expiry_hold:
                # Enforce physical-delivery guard from references/options-mechanics.md
                mode = "square_off"

            if mode == "square_off":
                should_sq = (
                    (data_handler.is_intraday and ts.time() >= sq_cutoff_time)
                    or is_last_bar_today
                )
                if not should_sq:
                    continue
                try:
                    px = data_handler.get_contract_price(c_key, "close")
                except KeyError:
                    px = pos.last_mark_price
                    if stats_counters is not None:
                        stats_counters["expiry_square_off_fallbacks"] = (
                            stats_counters.get("expiry_square_off_fallbacks", 0) + 1
                        )
                spot_px = data_handler.get_spot_price(pos.symbol, "close")
                close_side = Side.SELL if pos.quantity > 0 else Side.BUY
                self._apply_trade(
                    signal_timestamp=close_ts - pd.Timedelta(seconds=1),
                    fill_timestamp=close_ts,
                    symbol=pos.symbol,
                    contract=c_key,
                    segment=Segment.OPTIONS,
                    side=close_side,
                    quantity=abs(pos.quantity),
                    lot_size=pos.lot_size,
                    raw_price=max(pos.tick_size, px),
                    reason="expiry_square_off",
                    portfolio=portfolio,
                    ledger=ledger,
                    cost_calc=strategy.cost_calculator,
                    spot_price=spot_px,
                    expiry=pos.expiry,
                    strike_price=pos.strike_price,
                    option_type=pos.option_type,
                    tick_size=pos.tick_size,
                    is_stock_option=pos.is_stock_option,
                )
                portfolio.protective_orders.pop(c_key, None)

            elif mode == "hold_to_expiry":
                if not is_last_bar_today:
                    continue
                if pos.strike_price is None or pos.option_type is None:
                    raise ValueError(
                        f"Option position '{c_key}' missing strike_price/option_type for hold_to_expiry."
                    )
                spot_px = data_handler.get_spot_price(pos.symbol, "close")
                if spot_px is None:
                    raise ValueError(
                        f"Missing settlement spot price for '{pos.symbol}' on expiry {bar_date.date()}."
                    )
                pos_side = Side.BUY if pos.quantity > 0 else Side.SELL
                ex: OptionExerciseBreakdown = strategy.cost_calculator.calculate_option_exercise(
                    option_type=pos.option_type,
                    position_side=pos_side,
                    strike_price=pos.strike_price,
                    settlement_spot=spot_px,
                    quantity=abs(pos.quantity),
                    as_of=bar_date,
                )

                # Book exact expiry MTM + cash settlement + exercise STT
                mtm_to_expiry = (ex.intrinsic_per_unit - pos.last_mark_price) * pos.quantity
                realized_gross = (ex.intrinsic_per_unit - pos.avg_entry_price) * pos.quantity
                portfolio.cash += ex.net_settlement_cash
                portfolio.cumulative_gross_pnl += mtm_to_expiry
                portfolio.cumulative_statutory_and_brokerage += ex.exercise_stt

                portfolio.positions.pop(c_key, None)
                portfolio.protective_orders.pop(c_key, None)

                close_side = Side.SELL if pos.quantity > 0 else Side.BUY
                reason = "expiry_itm_exercise" if ex.is_itm else "expiry_otm_worthless"
                ledger.append(
                    LedgerEntry(
                        signal_timestamp=close_ts - pd.Timedelta(seconds=1),
                        fill_timestamp=close_ts,
                        symbol=pos.symbol,
                        contract=c_key,
                        segment=Segment.OPTIONS,
                        side=close_side,
                        quantity=abs(pos.quantity),
                        lots=pos.lots,
                        lot_size=pos.lot_size,
                        raw_price=ex.intrinsic_per_unit,
                        effective_fill_price=ex.intrinsic_per_unit,
                        notional=ex.intrinsic_per_unit * abs(pos.quantity),
                        brokerage=0.0,
                        exchange_txn=0.0,
                        sebi_fee=0.0,
                        stt=ex.exercise_stt,
                        stamp_duty=0.0,
                        dp_charge=0.0,
                        gst=0.0,
                        slippage=0.0,
                        statutory_and_brokerage=ex.exercise_stt,
                        total_cost=ex.exercise_stt,
                        realized_gross_pnl=realized_gross,
                        reason=reason,
                    )
                )

    def _execute_roll(
        self,
        *,
        ts: pd.Timestamp,
        fill_ts: pd.Timestamp,
        old_contract_key: str,
        roll_event: RollEvent,
        portfolio: PortfolioState,
        ledger: TradeLedger,
        strategy: Strategy,
        stats_counters: dict[str, int] | None = None,
    ) -> None:
        pos = portfolio.positions[old_contract_key]
        direction = 1 if pos.quantity > 0 else -1
        exit_qty = abs(pos.quantity)
        exit_side = Side.SELL if direction == 1 else Side.BUY
        entry_side = Side.BUY if direction == 1 else Side.SELL
        sig_ts = fill_ts - pd.Timedelta(hours=17, minutes=45)

        # 1. Exit expiring contract at raw roll_event.old_price
        self._apply_trade(
            signal_timestamp=sig_ts,
            fill_timestamp=fill_ts,
            symbol=pos.symbol,
            contract=roll_event.old_contract,
            segment=Segment.FUTURES,
            side=exit_side,
            quantity=exit_qty,
            lot_size=roll_event.old_lot_size,
            raw_price=roll_event.old_price,
            reason=f"roll_exit ({roll_event.trigger_reason})",
            portfolio=portfolio,
            ledger=ledger,
            cost_calc=strategy.cost_calculator,
        )

        # 2. Enter next-month contract preserving approximate notional across lot-size changes
        active_lots = max(1, exit_qty // max(1, roll_event.old_lot_size))
        if (
            strategy.rebalance_notional_on_lot_change
            and roll_event.new_lot_size != roll_event.old_lot_size
        ):
            old_notional = exit_qty * roll_event.old_price
            active_lots = max(
                1, int(np.floor(old_notional / (roll_event.new_price * roll_event.new_lot_size)))
            )
        entry_qty = active_lots * roll_event.new_lot_size

        self._apply_trade(
            signal_timestamp=sig_ts,
            fill_timestamp=fill_ts,
            symbol=pos.symbol,
            contract=roll_event.new_contract,
            segment=Segment.FUTURES,
            side=entry_side,
            quantity=entry_qty,
            lot_size=roll_event.new_lot_size,
            raw_price=roll_event.new_price,
            reason=f"roll_entry ({roll_event.trigger_reason})",
            portfolio=portfolio,
            ledger=ledger,
            cost_calc=strategy.cost_calculator,
        )

    def _validate_atomic_groups(
        self,
        *,
        ordered_intents: list[OrderIntent],
        fill_ts: pd.Timestamp,
        nav_at_open: float,
        data_handler: ClockGatedDataHandler,
        portfolio: PortfolioState,
        strategy: Strategy,
    ) -> tuple[set[str], set[str]]:
        """Pre-validate multi-leg atomic_group orders for all-or-nothing execution.

        Validates fill-time bar availability (`raw_open > 0`) for every leg and
        post-basket margin utilization (including estimated entry friction).
        """
        groups: dict[str, list[OrderIntent]] = {}
        for intent in ordered_intents:
            if intent.atomic_group is not None:
                groups.setdefault(intent.atomic_group, []).append(intent)

        if not groups:
            return set(), set()

        validated: set[str] = set()
        rejected: set[str] = set()

        running_positions: dict[str, Position] = {
            k: replace(v) for k, v in portfolio.positions.items()
        }
        running_equity = float(portfolio.total_equity)
        spot_map: dict[str, float] = {}
        for pos in running_positions.values():
            if pos.symbol not in spot_map:
                sp = data_handler.get_spot_price(pos.symbol, "open")
                if sp is not None:
                    spot_map[pos.symbol] = sp

        for group_id, group_intents in groups.items():
            sim_positions: dict[str, Position] = {
                k: replace(v) for k, v in running_positions.items()
            }
            est_friction = 0.0
            valid = True

            for intent in group_intents:
                sym = intent.symbol
                try:
                    if intent.explicit_contract is not None:
                        raw_open = data_handler.get_contract_price(intent.explicit_contract, "open")
                        meta = data_handler.get_active_contract_meta(sym, intent.explicit_contract)
                    else:
                        raw_open = data_handler.get_execution_price(sym, "open")
                        meta = data_handler.get_active_contract_meta(sym)
                except KeyError:
                    valid = False
                    break

                if not np.isfinite(raw_open) or raw_open <= 0:
                    valid = False
                    break

                contract = intent.explicit_contract or meta["contract"]
                lot_size = int(intent.explicit_lot_size or meta["lot_size"])
                tick_size = float(meta.get("tick_size", 0.05))
                expiry = intent.expiry if intent.expiry is not None else meta.get("expiry")
                strike = intent.strike_price if intent.strike_price is not None else meta.get("strike_price")
                otype = intent.option_type if intent.option_type is not None else meta.get("option_type")

                if (
                    strategy.defer_circuit_locked_fills
                    and intent.segment in (Segment.EQ_DELIVERY, Segment.EQ_INTRADAY)
                    and data_handler.is_bar_circuit_locked(contract)
                ):
                    valid = False
                    break

                current_qty = sim_positions[contract].quantity if contract in sim_positions else 0
                if intent.target_weight is not None:
                    target_notional = nav_at_open * intent.target_weight
                    if intent.segment in (Segment.FUTURES, Segment.OPTIONS):
                        lots = int(np.floor(abs(target_notional) / (raw_open * lot_size)))
                        target_qty = lots * lot_size * (1 if target_notional >= 0 else -1)
                    else:
                        shares = int(np.floor(abs(target_notional) / raw_open))
                        target_qty = shares * (1 if target_notional >= 0 else -1)
                    delta_qty = target_qty - current_qty
                elif intent.explicit_quantity is not None and intent.explicit_side is not None:
                    delta_qty = (
                        intent.explicit_quantity
                        if intent.explicit_side == Side.BUY
                        else -intent.explicit_quantity
                    )
                else:
                    valid = False
                    break

                if delta_qty == 0:
                    valid = False
                    break

                side = Side.BUY if delta_qty > 0 else Side.SELL
                qty = abs(delta_qty)

                if strategy.max_adv_participation is not None and strategy.max_adv_participation > 0:
                    adv20 = data_handler.get_causal_adv20(contract)
                    if adv20 is not None and adv20 > 0:
                        max_notional = adv20 * strategy.max_adv_participation
                        max_qty_adv = int(np.floor(max_notional / raw_open))
                        if lot_size > 1:
                            max_qty_adv = (max_qty_adv // lot_size) * lot_size
                        if qty > max_qty_adv:
                            qty = max_qty_adv
                            if qty <= 0:
                                valid = False
                                break

                if sym not in spot_map:
                    sp = data_handler.get_spot_price(sym, "open")
                    if sp is not None:
                        spot_map[sym] = sp
                spot_px = spot_map.get(sym)

                bar_vol = None
                crow = data_handler.get_contract_row(contract)
                if crow is not None and "volume" in crow:
                    try:
                        bar_vol = float(crow["volume"])
                    except Exception:
                        bar_vol = None

                cost = strategy.cost_calculator.calculate_leg(
                    segment=intent.segment,
                    side=side,
                    price=raw_open,
                    quantity=qty,
                    as_of=fill_ts,
                    timestamp=fill_ts,
                    bar_volume=bar_vol,
                    execution_style=intent.execution_style,
                    apply_dp_charge=False,
                    tick_size=tick_size,
                    spot_price=spot_px,
                    strike_price=strike,
                    option_type=otype,
                )
                est_friction += cost.total_cost

                signed_delta = qty if side == Side.BUY else -qty
                new_qty = current_qty + signed_delta
                if new_qty == 0:
                    sim_positions.pop(contract, None)
                elif contract in sim_positions:
                    sim_positions[contract].quantity = new_qty
                    sim_positions[contract].last_mark_price = raw_open
                else:
                    sim_positions[contract] = Position(
                        symbol=sym,
                        contract=contract,
                        segment=intent.segment,
                        quantity=new_qty,
                        lot_size=lot_size,
                        avg_entry_price=raw_open,
                        last_mark_price=raw_open,
                        expiry=expiry,
                        strike_price=strike,
                        option_type=otype,
                        tick_size=tick_size,
                        is_stock_option=intent.is_stock_option,
                    )

            if not valid:
                rejected.add(group_id)
                continue

            cur_margins = strategy.margin_model.compute_portfolio_margins(
                running_positions, spot_map
            )
            post_margins = strategy.margin_model.compute_portfolio_margins(
                sim_positions, spot_map
            )
            cur_total_margin = sum(cur_margins.values())
            post_total_margin = sum(post_margins.values())
            post_equity = running_equity - est_friction
            max_margin = post_equity * strategy.margin_model.max_margin_utilization

            if post_total_margin > max_margin and post_total_margin > cur_total_margin:
                rejected.add(group_id)
            else:
                validated.add(group_id)
                running_positions = sim_positions
                running_equity = post_equity

        return validated, rejected

    def _execute_pending_orders(
        self,
        *,
        fill_ts: pd.Timestamp,
        orders: list[OrderIntent],
        data_handler: ClockGatedDataHandler,
        portfolio: PortfolioState,
        ledger: TradeLedger,
        strategy: Strategy,
        stats_counters: dict[str, int],
    ) -> list[OrderIntent]:
        # Deduplicate target-weight orders per symbol while preserving distinct explicit contract legs
        final_orders: list[OrderIntent] = []
        seen_target_weights: dict[str, int] = {}
        for o in orders:
            if o.target_weight is not None and o.explicit_contract is None:
                if o.symbol in seen_target_weights:
                    final_orders[seen_target_weights[o.symbol]] = o
                else:
                    seen_target_weights[o.symbol] = len(final_orders)
                    final_orders.append(o)
            else:
                final_orders.append(o)

        # Order execution priority:
        # 0 = exits/closes, 1 = long option wings (so hedge margin relief applies), 2 = other entries
        def _priority(o: OrderIntent) -> int:
            if o.target_weight is not None and o.target_weight == 0.0:
                return 0
            if o.explicit_contract and o.explicit_contract in portfolio.positions:
                pos = portfolio.positions[o.explicit_contract]
                if (pos.quantity > 0 and o.explicit_side == Side.SELL) or (
                    pos.quantity < 0 and o.explicit_side == Side.BUY
                ):
                    return 0
            if o.segment == Segment.OPTIONS and o.explicit_side == Side.BUY:
                return 1
            return 2

        ordered_intents = sorted(final_orders, key=_priority)
        nav_at_open = portfolio.total_equity
        deferred: list[OrderIntent] = []

        # Pre-flight validation for atomic multi-leg groups (all-or-nothing)
        validated_atomic_groups, rejected_atomic_groups = self._validate_atomic_groups(
            ordered_intents=ordered_intents,
            fill_ts=fill_ts,
            nav_at_open=nav_at_open,
            data_handler=data_handler,
            portfolio=portfolio,
            strategy=strategy,
        )

        for intent in ordered_intents:
            if intent.atomic_group is not None and intent.atomic_group in rejected_atomic_groups:
                continue
            sym = intent.symbol
            try:
                if intent.explicit_contract is not None:
                    raw_open = data_handler.get_contract_price(intent.explicit_contract, "open")
                    meta = data_handler.get_active_contract_meta(sym, intent.explicit_contract)
                else:
                    raw_open = data_handler.get_execution_price(sym, "open")
                    meta = data_handler.get_active_contract_meta(sym)
            except KeyError:
                continue

            if not np.isfinite(raw_open) or raw_open <= 0:
                continue

            contract = intent.explicit_contract or meta["contract"]
            lot_size = int(intent.explicit_lot_size or meta["lot_size"])
            tick_size = float(meta.get("tick_size", 0.05))
            expiry = intent.expiry if intent.expiry is not None else meta.get("expiry")
            strike = intent.strike_price if intent.strike_price is not None else meta.get("strike_price")
            otype = intent.option_type if intent.option_type is not None else meta.get("option_type")

            # Liquidity Guard 1: Circuit-locked cash equity bars defer fill to next session
            if (
                strategy.defer_circuit_locked_fills
                and intent.segment in (Segment.EQ_DELIVERY, Segment.EQ_INTRADAY)
                and data_handler.is_bar_circuit_locked(contract)
            ):
                stats_counters["deferred_circuit"] += 1
                deferred.append(intent)
                continue

            current_qty = portfolio.positions[contract].quantity if contract in portfolio.positions else 0

            if intent.target_weight is not None:
                target_notional = nav_at_open * intent.target_weight
                if intent.segment in (Segment.FUTURES, Segment.OPTIONS):
                    lots = int(np.floor(abs(target_notional) / (raw_open * lot_size)))
                    target_qty = lots * lot_size * (1 if target_notional >= 0 else -1)
                else:
                    shares = int(np.floor(abs(target_notional) / raw_open))
                    target_qty = shares * (1 if target_notional >= 0 else -1)
                delta_qty = target_qty - current_qty
            elif intent.explicit_quantity is not None and intent.explicit_side is not None:
                delta_qty = (
                    intent.explicit_quantity
                    if intent.explicit_side == Side.BUY
                    else -intent.explicit_quantity
                )
            else:
                continue

            if delta_qty == 0:
                continue

            side = Side.BUY if delta_qty > 0 else Side.SELL
            qty = abs(delta_qty)

            # Liquidity Guard 2: Trailing ADV_20 participation cap (strictly causal)
            if strategy.max_adv_participation is not None and strategy.max_adv_participation > 0:
                adv20 = data_handler.get_causal_adv20(contract)
                if adv20 is not None and adv20 > 0:
                    max_notional = adv20 * strategy.max_adv_participation
                    max_qty_adv = int(np.floor(max_notional / raw_open))
                    if lot_size > 1:
                        max_qty_adv = (max_qty_adv // lot_size) * lot_size
                    if qty > max_qty_adv:
                        stats_counters["adv_capped"] += 1
                        qty = max_qty_adv
                        if qty <= 0:
                            continue

            # Margin Utilization Guard on expanding Futures or Short Options
            # (Skipped for already-validated atomic_group legs whose basket margin was pre-checked.)
            portfolio.recompute_margins(data_handler, "open")
            spot_px = data_handler.get_spot_price(sym, "open")

            signed_try = qty if side == Side.BUY else -qty
            is_expanding = abs(current_qty + signed_try) > abs(current_qty)
            if (
                intent.atomic_group not in validated_atomic_groups
                and is_expanding
                and (
                    intent.segment == Segment.FUTURES
                    or (intent.segment == Segment.OPTIONS and (current_qty + signed_try) < 0)
                )
            ):
                max_margin = portfolio.total_equity * strategy.margin_model.max_margin_utilization
                avail_margin = max(0.0, max_margin - portfolio.total_margin_blocked)
                add_qty_needed = abs(current_qty + signed_try) - abs(current_qty)
                if intent.segment == Segment.FUTURES:
                    margin_per_lot = raw_open * lot_size * strategy.margin_model.futures_margin_pct
                    max_add_lots = int(np.floor(avail_margin / margin_per_lot)) if margin_per_lot > 0 else 0
                else:
                    ref_spot = float(spot_px or strike or raw_open)
                    unmatched_long = strategy.margin_model.unmatched_long_hedge_qty(
                        portfolio.positions, sym, expiry, otype
                    )
                    hedged_lots_avail = unmatched_long // max(1, lot_size)
                    hedged_lot_margin = (
                        ref_spot
                        * lot_size
                        * strategy.margin_model.option_short_margin_pct
                        * (1.0 - strategy.margin_model.hedged_spread_margin_credit)
                    )
                    naked_lot_margin = (
                        ref_spot * lot_size * strategy.margin_model.option_short_margin_pct
                    )
                    if hedged_lots_avail > 0 and hedged_lot_margin > 0:
                        affordable_hedged = min(
                            hedged_lots_avail, int(np.floor(avail_margin / hedged_lot_margin))
                        )
                        rem_margin = max(0.0, avail_margin - affordable_hedged * hedged_lot_margin)
                    else:
                        affordable_hedged = 0
                        rem_margin = avail_margin

                    if affordable_hedged < hedged_lots_avail:
                        max_add_lots = affordable_hedged
                    else:
                        affordable_naked = (
                            int(np.floor(rem_margin / naked_lot_margin))
                            if naked_lot_margin > 0
                            else 0
                        )
                        max_add_lots = affordable_hedged + affordable_naked

                allowed_add_qty = min(add_qty_needed, max_add_lots * lot_size)
                qty = (qty - add_qty_needed) + allowed_add_qty
                if qty <= 0:
                    continue

            bar_vol = None
            crow = data_handler.get_contract_row(contract)
            if crow is not None and "volume" in crow:
                try:
                    bar_vol = float(crow["volume"])
                except Exception:
                    bar_vol = None

            self._apply_trade(
                signal_timestamp=intent.signal_timestamp,
                fill_timestamp=fill_ts,
                symbol=sym,
                contract=contract,
                segment=intent.segment,
                side=side,
                quantity=qty,
                lot_size=lot_size,
                raw_price=raw_open,
                reason=intent.reason,
                portfolio=portfolio,
                ledger=ledger,
                cost_calc=strategy.cost_calculator,
                spot_price=spot_px,
                expiry=expiry,
                strike_price=strike,
                option_type=otype,
                tick_size=tick_size,
                is_stock_option=intent.is_stock_option,
                protective_order=intent.protective_order,
                bar_volume=bar_vol,
                execution_style=intent.execution_style,
            )
            portfolio.recompute_margins(data_handler, "open")

        return deferred

    @staticmethod
    def _apply_trade(
        *,
        signal_timestamp: pd.Timestamp,
        fill_timestamp: pd.Timestamp,
        symbol: str,
        contract: str,
        segment: Segment,
        side: Side,
        quantity: int,
        lot_size: int,
        raw_price: float,
        reason: str,
        portfolio: PortfolioState,
        ledger: TradeLedger,
        cost_calc: NSECostCalculator,
        spot_price: float | None = None,
        expiry: pd.Timestamp | None = None,
        strike_price: float | None = None,
        option_type: OptionType | None = None,
        tick_size: float = 0.05,
        is_stock_option: bool = False,
        protective_order: ProtectiveOrder | None = None,
        bar_volume: float | None = None,
        execution_style: ExecutionStyle | None = None,
    ) -> None:
        if quantity <= 0:
            return

        cost: CostBreakdown = cost_calc.calculate_leg(
            segment=segment,
            side=side,
            price=raw_price,
            quantity=quantity,
            as_of=fill_timestamp,
            tick_size=tick_size,
            spot_price=spot_price,
            strike_price=strike_price,
            option_type=option_type,
            bar_volume=bar_volume,
            execution_style=execution_style,
        )

        signed_qty = quantity if side == Side.BUY else -quantity
        existing = portfolio.positions.get(contract)
        realized_gross_pnl = 0.0

        # Unified exact mark-to-fill accounting (guarantees reconciliation_gap == 0.0)
        if existing is not None:
            mtm_existing = (raw_price - existing.last_mark_price) * existing.quantity
            portfolio.cumulative_gross_pnl += mtm_existing
            if segment == Segment.FUTURES:
                portfolio.cash += mtm_existing

            if (existing.quantity * signed_qty) < 0:
                closed_qty = min(abs(existing.quantity), quantity)
                old_dir = 1 if existing.quantity > 0 else -1
                realized_gross_pnl = (raw_price - existing.avg_entry_price) * closed_qty * old_dir

        if segment != Segment.FUTURES:
            # Cash equities & long/short options settle full trade notional in cash
            portfolio.cash -= signed_qty * raw_price

        # Deduct statutory/brokerage + slippage cleanly from cash
        portfolio.cash -= cost.total_cost
        portfolio.cumulative_statutory_and_brokerage += cost.statutory_and_brokerage
        portfolio.cumulative_slippage += cost.slippage

        # Update position
        if existing is None:
            new_qty = signed_qty
            new_avg = raw_price
        else:
            new_qty = existing.quantity + signed_qty
            if new_qty == 0:
                new_avg = 0.0
            elif existing.quantity * signed_qty > 0:
                new_avg = (
                    (abs(existing.quantity) * existing.avg_entry_price) + (quantity * raw_price)
                ) / abs(new_qty)
            elif abs(signed_qty) < abs(existing.quantity):
                new_avg = existing.avg_entry_price
            else:
                new_avg = raw_price

        if new_qty == 0:
            portfolio.positions.pop(contract, None)
            portfolio.protective_orders.pop(contract, None)
        else:
            portfolio.positions[contract] = Position(
                symbol=symbol,
                contract=contract,
                segment=segment,
                quantity=new_qty,
                lot_size=lot_size,
                avg_entry_price=new_avg,
                last_mark_price=raw_price,
                margin_blocked=portfolio.margin_model.required_margin_single(
                    segment,
                    abs(new_qty) * raw_price,
                    quantity=new_qty,
                    underlying_spot=spot_price or strike_price,
                ),
                expiry=expiry if expiry is not None else (existing.expiry if existing else None),
                strike_price=strike_price if strike_price is not None else (existing.strike_price if existing else None),
                option_type=option_type if option_type is not None else (existing.option_type if existing else None),
                tick_size=tick_size,
                is_stock_option=is_stock_option or (existing.is_stock_option if existing else False),
            )
            if protective_order is not None:
                po_copy = replace(protective_order)
                if po_copy.trailing_stop_pct is not None and po_copy.best_favorable_price is None:
                    po_copy.best_favorable_price = raw_price
                portfolio.protective_orders[contract] = po_copy

        ledger.append(
            LedgerEntry(
                signal_timestamp=signal_timestamp,
                fill_timestamp=fill_timestamp,
                symbol=symbol,
                contract=contract,
                segment=segment,
                side=side,
                quantity=quantity,
                lots=quantity // max(1, lot_size),
                lot_size=lot_size,
                raw_price=raw_price,
                effective_fill_price=cost.effective_fill_price,
                notional=cost.notional,
                brokerage=cost.brokerage,
                exchange_txn=cost.exchange_txn,
                sebi_fee=cost.sebi_fee,
                stt=cost.stt,
                stamp_duty=cost.stamp_duty,
                dp_charge=cost.dp_charge,
                gst=cost.gst,
                slippage=cost.slippage,
                statutory_and_brokerage=cost.statutory_and_brokerage,
                total_cost=cost.total_cost,
                realized_gross_pnl=realized_gross_pnl,
                reason=reason,
            )
        )


class ScreeningEngine(BaseBacktestEngine):
    """Fast research engine running the same Strategy spec on fractional weights."""

    def __init__(self, flat_one_way_cost_bps: float = 10.0) -> None:
        self.flat_one_way_cost_bps = flat_one_way_cost_bps

    def run(
        self,
        strategy: Strategy,
        data_handler: ClockGatedDataHandler,
        *,
        start_date: str | pd.Timestamp | None = None,
        end_date: str | pd.Timestamp | None = None,
    ) -> BacktestResult:
        data_handler.reset_clock()
        for trig in strategy.triggers:
            if hasattr(trig, "reset"):
                trig.reset()

        timestamps = data_handler.calendar
        if start_date is not None:
            s_dt = pd.Timestamp(start_date)
            timestamps = [t for t in timestamps if t >= s_dt]
        if end_date is not None:
            e_dt = pd.Timestamp(end_date)
            timestamps = [t for t in timestamps if t <= e_dt]
        if not timestamps:
            raise ValueError("No trading bars found in requested range.")

        dummy_portfolio = PortfolioState(strategy.initial_capital, strategy.margin_model)
        current_weights: dict[str, float] = {}
        pending_weights: dict[str, float] | None = None
        equity = strategy.initial_capital
        peak = equity
        prev_close: dict[str, float] = {}
        total_friction = 0.0
        total_gross_pnl = 0.0
        rows: list[dict[str, Any]] = []

        for ts in timestamps:
            data_handler.set_clock(ts, "open")
            open_prices: dict[str, float] = {}
            for sym in data_handler.get_available_symbols():
                open_prices[sym] = data_handler.get_execution_price(sym, "open")

            overnight_pnl = 0.0
            for sym, w in current_weights.items():
                if sym in prev_close and sym in open_prices and prev_close[sym] > 0:
                    overnight_pnl += equity * w * ((open_prices[sym] / prev_close[sym]) - 1.0)
            equity += overnight_pnl
            total_gross_pnl += overnight_pnl

            if pending_weights is not None:
                all_syms = set(current_weights.keys()) | set(pending_weights.keys())
                turnover = sum(abs(pending_weights.get(s, 0.0) - current_weights.get(s, 0.0)) for s in all_syms)
                cost_inr = equity * turnover * (self.flat_one_way_cost_bps / 10_000.0)
                equity -= cost_inr
                total_friction += cost_inr
                current_weights = {s: w for s, w in pending_weights.items() if abs(w) > 1e-9}
                pending_weights = None

            data_handler.set_clock(ts, "close")
            close_prices: dict[str, float] = {}
            for sym in data_handler.get_available_symbols():
                close_prices[sym] = data_handler.get_execution_price(sym, "close")

            intraday_pnl = 0.0
            for sym, w in current_weights.items():
                if sym in open_prices and sym in close_prices and open_prices[sym] > 0:
                    intraday_pnl += equity * w * ((close_prices[sym] / open_prices[sym]) - 1.0)
            equity += intraday_pnl
            total_gross_pnl += intraday_pnl
            peak = max(peak, equity)

            rows.append(
                {
                    "timestamp": ts,
                    "date": ts.normalize(),
                    "equity": equity,
                    "daily_gross_pnl": overnight_pnl + intraday_pnl,
                    "drawdown": (equity / peak) - 1.0,
                }
            )

            dummy_portfolio.cash = equity
            dummy_portfolio.peak_equity = peak
            intents: list[OrderIntent] = []
            for trig in strategy.triggers:
                if trig.triggered(ts, data_handler, dummy_portfolio):
                    for action in trig.actions:
                        intents.extend(action.generate_orders(ts, data_handler, dummy_portfolio))
            if intents:
                pending_weights = {
                    i.symbol: float(i.target_weight)
                    for i in intents
                    if i.target_weight is not None
                }
            prev_close = close_prices

        reconciliation = {
            "initial_capital_inr": strategy.initial_capital,
            "ending_equity_inr": equity,
            "gross_trading_pnl_inr": total_gross_pnl,
            "cash_accrual_inr": 0.0,
            "total_friction_inr": total_friction,
            "reconciliation_gap_inr": equity - (strategy.initial_capital + total_gross_pnl - total_friction),
        }
        return BacktestResult(
            strategy_name=strategy.name,
            engine_name="ScreeningEngine",
            equity_curve=pd.DataFrame(rows),
            ledger=TradeLedger().to_dataframe(),
            reconciliation=reconciliation,
        )
