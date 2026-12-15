"""Post-April 2026 NSE/Upstox transaction cost calculator (Cash Equities,
Futures & Options), pluggable slippage models, and ratio-adjusted continuous
futures stitcher with explicit roll legs.

Milestone 3.1 upgrade (100% backwards-compatible with v1 imports):
- Adds `Segment.OPTIONS` with post-April 1, 2026 statutory rates:
    * 0.15% sell-side STT on option premium
    * 0.15% exercise STT on intrinsic value for exercised ITM long options
    * 0.03553% NSE options exchange transaction + IPFT charge (NSE/FA/73061; total unchanged by the 1 Mar 2026 split)
    * Flat Rs 20/order Upstox brokerage, 0.003% buy stamp duty, 0.0001% SEBI, 18% GST
- Adds `OptionType`, `OptionExerciseBreakdown`, and `calculate_option_exercise()`
  for cash-settled index option expiry (OTM worthless vs. ITM intrinsic settlement).
- Adds pluggable `SlippageModel` classes:
    * `FixedBpsSlippage` (default baseline for cash/futures)
    * `ATRImpactSlippage` (volatility + ADV participation impact)
    * `OptionMoneynessSlippage` (tick-floored, moneyness-scaled spread for options)
- Adds `calculate_basket_costs()` for multi-leg option structures (straddles,
  strangles, vertical spreads, iron condors).
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Sequence
from dataclasses import dataclass, replace
from decimal import ROUND_HALF_UP, Decimal
from enum import Enum
from typing import Literal

import numpy as np
import pandas as pd

# ---------------------------------------------------------------------------
# Enums & Verified Rate Schedules
# ---------------------------------------------------------------------------

class Segment(str, Enum):
    EQ_DELIVERY = "eq_delivery"
    EQ_INTRADAY = "eq_intraday"
    FUTURES = "futures"
    OPTIONS = "options"


class Side(str, Enum):
    BUY = "BUY"
    SELL = "SELL"


class OptionType(str, Enum):
    CE = "CE"
    PE = "PE"


class CostRegime(str, Enum):
    CURRENT_2026 = "current_2026"      # Post-Apr 1, 2026 STT (NSE fee totals are the same since ~Oct 2024)
    PRE_APRIL_2026 = "pre_april_2026"  # Oct 2024 - Feb/Mar 2026 historical rates
    DATED = "dated"                    # Per-trade-date schedule (see `rates_for_date`); needs `as_of`


class RollRule(str, Enum):
    CALENDAR = "calendar"          # Roll N trading days before expiry
    OI_CROSSOVER = "oi_crossover"  # Trigger on next_OI > near_OI at t close, fill at t+1


class ExecutionStyle(str, Enum):
    AGGRESSIVE_CROSS = "aggressive_cross"  # Crosses spread, immediate fill, pays half-spread + market impact
    PASSIVE_JOIN = "passive_join"          # Joins BBO queue, 0 spread cross, pays queue adverse selection
    MIDPOINT_PEG = "midpoint_peg"          # Pegged at midpoint, 0 spread cross, pays half market impact


@dataclass(frozen=True)
class SegmentRates:
    brokerage_flat_cap: float
    brokerage_pct: float | None  # None = flat fee per order regardless of notional
    stt_buy: float
    stt_sell: float
    exchange_txn: float          # Includes NSE IPFT (combined effective Mar 1, 2026)
    sebi_turnover: float
    stamp_duty_buy: float
    dp_sell_per_scrip_day: float
    stt_exercise: float = 0.0    # Charged to buyer on ITM option exercise (intrinsic value)
    gst_rate: float = 0.18


# Verified schedules for Upstox + NSE
RATE_SCHEDULES: dict[CostRegime, dict[Segment, SegmentRates]] = {
    CostRegime.CURRENT_2026: {
        Segment.EQ_DELIVERY: SegmentRates(
            brokerage_flat_cap=20.0,
            brokerage_pct=None,
            stt_buy=0.001,          # 0.10%
            stt_sell=0.001,         # 0.10%
            exchange_txn=0.0000307, # 0.00307% (Mar 1, 2026)
            sebi_turnover=0.000001, # Rs 10 / crore
            stamp_duty_buy=0.00015, # 0.015%
            dp_sell_per_scrip_day=20.0,
        ),
        Segment.EQ_INTRADAY: SegmentRates(
            brokerage_flat_cap=20.0,
            brokerage_pct=0.001,    # min(Rs 20, 0.10%)
            stt_buy=0.0,
            stt_sell=0.00025,       # 0.025% sell only
            exchange_txn=0.0000307, # 0.00307% (Mar 1, 2026)
            sebi_turnover=0.000001,
            stamp_duty_buy=0.00003, # 0.003%
            dp_sell_per_scrip_day=0.0,
        ),
        Segment.FUTURES: SegmentRates(
            brokerage_flat_cap=20.0,
            brokerage_pct=0.0005,   # min(Rs 20, 0.05%)
            stt_buy=0.0,
            stt_sell=0.0005,        # 0.05% sell only (Apr 1, 2026)
            exchange_txn=0.0000183, # 0.00183% (Mar 1, 2026)
            sebi_turnover=0.000001,
            stamp_duty_buy=0.00002, # 0.002%
            dp_sell_per_scrip_day=0.0,
        ),
        Segment.OPTIONS: SegmentRates(
            brokerage_flat_cap=20.0,
            brokerage_pct=None,     # Flat Rs 20 per executed option order
            stt_buy=0.0,
            stt_sell=0.0015,        # 0.15% sell only on premium (Apr 1, 2026)
            exchange_txn=0.0003553, # 0.03553% on premium incl. IPFT (Mar 1, 2026)
            sebi_turnover=0.000001, # Rs 10 / crore on premium
            stamp_duty_buy=0.00003, # 0.003% buy only on premium
            dp_sell_per_scrip_day=0.0,
            stt_exercise=0.0015,    # 0.15% on intrinsic value for exercised ITM options
        ),
    },
    CostRegime.PRE_APRIL_2026: {
        Segment.EQ_DELIVERY: SegmentRates(
            brokerage_flat_cap=20.0,
            brokerage_pct=None,
            stt_buy=0.001,
            stt_sell=0.001,
            exchange_txn=0.0000307,  # 297 txn + 10 IPFT per crore (NSE/FA/73061 'existing' total)
            sebi_turnover=0.000001,
            stamp_duty_buy=0.00015,
            dp_sell_per_scrip_day=20.0,
        ),
        Segment.EQ_INTRADAY: SegmentRates(
            brokerage_flat_cap=20.0,
            brokerage_pct=0.001,
            stt_buy=0.0,
            stt_sell=0.00025,
            exchange_txn=0.0000307,  # 297 txn + 10 IPFT per crore
            sebi_turnover=0.000001,
            stamp_duty_buy=0.00003,
            dp_sell_per_scrip_day=0.0,
        ),
        Segment.FUTURES: SegmentRates(
            brokerage_flat_cap=20.0,
            brokerage_pct=0.0005,
            stt_buy=0.0,
            stt_sell=0.0002,        # 0.02% prior to Apr 1, 2026
            exchange_txn=0.0000183,  # 173 txn + 10 IPFT per crore
            sebi_turnover=0.000001,
            stamp_duty_buy=0.00002,
            dp_sell_per_scrip_day=0.0,
        ),
        Segment.OPTIONS: SegmentRates(
            brokerage_flat_cap=20.0,
            brokerage_pct=None,
            stt_buy=0.0,
            stt_sell=0.0010,        # 0.10% Oct 2024 - Mar 2026
            exchange_txn=0.0003553, # 3,503 txn + 50 IPFT per crore of premium (NSE/FA/73061 'existing' total)
            sebi_turnover=0.000001,
            stamp_duty_buy=0.00003,
            dp_sell_per_scrip_day=0.0,
            stt_exercise=0.00125,   # 0.125% prior to Apr 1, 2026
        ),
    },
}


# ---------------------------------------------------------------------------
# Dated (point-in-time) schedule for multi-year backtests: CostRegime.DATED
# ---------------------------------------------------------------------------
# Each history is a list of (effective_date, value), ascending. Confidence tags:
#   "high"   - statutory rate we are confident about for the stated period
#   "medium" - believed correct, but confirm against the exchange/SEBI circular
#   "low"    - approximation applied backwards; verify before relying on attribution
# Use `dated_rate_provenance()` to see which inputs a given date relied on.

_D = pd.Timestamp

# STT: values from 2024-10-01 onward are verified against NSE's STT circular mirror (old rate up to
# 31 Mar 2026: futures 0.02%, option sale 0.10%, exercise 0.125%; new from 1 Apr 2026: 0.05% / 0.15% / 0.15%).
# Earlier steps are from memory of the 2023 and earlier Finance Acts ("medium").
STT_FUTURES_SELL_HISTORY: list[tuple[pd.Timestamp, float, str]] = [
    (_D("2000-01-01"), 0.0001, "medium"),    # 0.01%
    (_D("2023-04-01"), 0.000125, "medium"),  # 0.0125%
    (_D("2024-10-01"), 0.0002, "high"),      # 0.02%
    (_D("2026-04-01"), 0.0005, "high"),      # 0.05% (verified)
]
STT_OPTIONS_SELL_HISTORY: list[tuple[pd.Timestamp, float, str]] = [
    (_D("2000-01-01"), 0.0005, "medium"),    # 0.05% of premium
    (_D("2023-04-01"), 0.000625, "medium"),  # 0.0625%
    (_D("2024-10-01"), 0.001, "high"),       # 0.10%
    (_D("2026-04-01"), 0.0015, "high"),      # 0.15% (verified)
]
STT_OPTIONS_EXERCISE_HISTORY: list[tuple[pd.Timestamp, float, str]] = [
    (_D("2000-01-01"), 0.00125, "high"),    # 0.125% of intrinsic value (verified as the rate up to 31 Mar 2026)
    (_D("2026-04-01"), 0.0015, "high"),     # 0.15% (verified)
]
GST_HISTORY: list[tuple[pd.Timestamp, float, str]] = [
    (_D("2000-01-01"), 0.145, "medium"),  # service tax 14.5%
    (_D("2016-06-01"), 0.15, "high"),     # 15% incl. Krishi Kalyan cess
    (_D("2017-07-01"), 0.18, "high"),     # GST 18%
]
# NSE exchange transaction charges (transaction charge + IPFT), as a fraction of traded value
# (premium for options). Sources: NSE circulars NSE/FA/73061 (27 Feb 2026: totals 307 / 183 / 3,553 per
# crore, both before and from 1 Mar 2026) and NSE/FA/56129 (effective 1 Apr 2023; first-slab headline rates
# per lakh: cash 3.25, futures 1.90, options 50.0, replacing 3.45 / 2.00 / 53.0). Monthly turnover slabs
# lower the incremental rate for very large members; retail brokers typically pass on the headline rate.
# The IPFT start date and the pre-Dec-2020 rates were not verified (those steps are tagged "low").
EXCHANGE_TXN_HISTORY: dict[str, list[tuple[pd.Timestamp, float, str]]] = {
    "cash": [
        (_D("2000-01-01"), 0.0000345, "low"),
        (_D("2023-04-01"), 0.0000325, "medium"),
        (_D("2024-10-01"), 0.0000307, "medium"),   # 297 + 10 IPFT per crore
        (_D("2026-03-01"), 0.0000307, "high"),     # 306.99 + 0.01 per crore
    ],
    "futures": [
        (_D("2000-01-01"), 0.00002, "low"),
        (_D("2023-04-01"), 0.000019, "medium"),
        (_D("2024-10-01"), 0.0000183, "medium"),   # 173 + 10 IPFT per crore
        (_D("2026-03-01"), 0.0000183, "high"),
    ],
    "options": [
        (_D("2000-01-01"), 0.00053, "low"),
        (_D("2023-04-01"), 0.0005, "medium"),
        (_D("2024-10-01"), 0.0003553, "medium"),   # 3,503 + 50 IPFT per crore of premium
        (_D("2026-03-01"), 0.0003553, "high"),
    ],
}


def _exchange_group(segment: Segment) -> str:
    return {Segment.FUTURES: "futures", Segment.OPTIONS: "options"}.get(segment, "cash")
STAMP_DUTY_UNIFORM_DATE = _D("2020-07-01")  # uniform national stamp duty from 1 Jul 2020


def _step_value(history: list[tuple[pd.Timestamp, float, str]], as_of: pd.Timestamp) -> tuple[float, str]:
    chosen = history[0]
    for entry in history:
        if entry[0] <= as_of:
            chosen = entry
        else:
            break
    return chosen[1], chosen[2]


def rates_for_date(segment: Segment, as_of: pd.Timestamp | str) -> SegmentRates:
    """Point-in-time `SegmentRates` for `segment` on trade date `as_of`.

    Composition: start from the CURRENT_2026 constants (brokerage, stamp duty, SEBI fee, DP) and
    override STT, GST and the exchange charge from the dated histories above. Delivery (0.1% each
    side) and intraday (0.025% sell) STT are unchanged over 2016-2026 (verified).
    """
    ts = pd.Timestamp(as_of).tz_localize(None).normalize() if pd.Timestamp(as_of).tzinfo else pd.Timestamp(as_of).normalize()
    base = RATE_SCHEDULES[CostRegime.CURRENT_2026][segment]
    gst, _ = _step_value(GST_HISTORY, ts)
    exch, _ = _step_value(EXCHANGE_TXN_HISTORY[_exchange_group(segment)], ts)
    overrides: dict[str, float] = {"gst_rate": gst, "exchange_txn": exch}
    if segment == Segment.FUTURES:
        overrides["stt_sell"], _ = _step_value(STT_FUTURES_SELL_HISTORY, ts)
    elif segment == Segment.OPTIONS:
        overrides["stt_sell"], _ = _step_value(STT_OPTIONS_SELL_HISTORY, ts)
        overrides["stt_exercise"], _ = _step_value(STT_OPTIONS_EXERCISE_HISTORY, ts)
    return replace(base, **overrides)


def dated_rate_provenance(segment: Segment, as_of: pd.Timestamp | str) -> list[dict[str, str]]:
    """List each dated input used for `as_of` with its confidence tag and caveat."""
    ts_raw = pd.Timestamp(as_of)
    ts = ts_raw.tz_localize(None).normalize() if ts_raw.tzinfo else ts_raw.normalize()
    rows: list[dict[str, str]] = []
    _, c = _step_value(GST_HISTORY, ts)
    rows.append({"field": "gst_rate", "confidence": c, "note": "service tax/GST history"})
    if segment == Segment.FUTURES:
        _, c = _step_value(STT_FUTURES_SELL_HISTORY, ts)
        rows.append({"field": "stt_sell", "confidence": c, "note": "futures STT history"})
    if segment == Segment.OPTIONS:
        _, c = _step_value(STT_OPTIONS_SELL_HISTORY, ts)
        rows.append({"field": "stt_sell", "confidence": c, "note": "options sell STT history"})
        _, c = _step_value(STT_OPTIONS_EXERCISE_HISTORY, ts)
        rows.append({"field": "stt_exercise", "confidence": c, "note": "options exercise STT history"})
    _, c = _step_value(EXCHANGE_TXN_HISTORY[_exchange_group(segment)], ts)
    rows.append({
        "field": "exchange_txn",
        "confidence": c,
        "note": "NSE/FA/73061 (from 2026-03-01 verified); earlier steps from NSE/FA/56129 headline slab; IPFT start date unverified",
    })
    rows.append({
        "field": "stamp_duty_buy",
        "confidence": "high" if ts >= STAMP_DUTY_UNIFORM_DATE else "low",
        "note": "state-wise stamp duty before 1 Jul 2020; uniform rate applied backwards",
    })
    rows.append({
        "field": "brokerage/dp",
        "confidence": "low" if ts < pd.Timestamp("2022-01-01") else "medium",
        "note": "assumes today's Upstox plan; historical plans differed",
    })
    return rows


def _round_half_up_rupee(amount: float) -> float:
    """Round STT to the nearest rupee (paise >= 50 rounds up)."""
    return float(Decimal(f"{amount:.8f}").quantize(Decimal(1), rounding=ROUND_HALF_UP))


# ---------------------------------------------------------------------------
# Pluggable Slippage Models (Cash, Futures & Moneyness-Aware Options)
# ---------------------------------------------------------------------------

def get_tod_spread_multiplier(timestamp: pd.Timestamp | str | None) -> float:
    """Return time-of-day bid-ask spread multiplier Phi_TOD(t) for NSE trading hours (IST).

    - 09:15 <= t < 09:30: 2.2x (Open Discovery / wide morning spreads)
    - 09:30 <= t < 10:00: 1.4x (Morning settling)
    - 10:00 <= t < 14:45: 1.0x (Core continuous trading)
    - 14:45 <= t < 15:15: 1.2x (Pre-close / rollover positioning)
    - 15:15 <= t <= 15:30: 1.8x (Expiry settlement / close volatility)
    - Outside / None: 1.0x
    """
    if timestamp is None:
        return 1.0
    try:
        ts = pd.Timestamp(timestamp)
        if ts.tzinfo is not None:
            ts = ts.tz_convert("Asia/Kolkata")
        minute_of_day = ts.hour * 60 + ts.minute
        if 555 <= minute_of_day < 570:     # 09:15 - 09:29:59
            return 2.2
        elif 570 <= minute_of_day < 600:   # 09:30 - 09:59:59
            return 1.4
        elif 600 <= minute_of_day < 885:   # 10:00 - 14:44:59
            return 1.0
        elif 885 <= minute_of_day < 915:   # 14:45 - 15:14:59
            return 1.2
        elif 915 <= minute_of_day <= 930:  # 15:15 - 15:30:00
            return 1.8
        else:
            return 1.0
    except Exception:
        return 1.0


class SlippageModel(ABC):
    """Computes per-unit price slippage (INR) before scaling by stress multiplier."""

    @abstractmethod
    def slippage_per_unit(
        self,
        *,
        segment: Segment,
        side: Side,
        price: float,
        quantity: int,
        tick_size: float = 0.05,
        atr: float | None = None,
        adv_notional: float | None = None,
        spot_price: float | None = None,
        strike_price: float | None = None,
        option_type: OptionType | None = None,
        timestamp: pd.Timestamp | str | None = None,
        bar_volume: float | None = None,
        execution_style: ExecutionStyle | str | None = None,
        **kwargs: object,
    ) -> float:
        ...


@dataclass(frozen=True)
class FixedBpsSlippage(SlippageModel):
    """Fixed basis-point slippage per side (default baseline for cash & futures)."""

    bps: float = 3.0

    def slippage_per_unit(
        self,
        *,
        segment: Segment,
        side: Side,
        price: float,
        quantity: int,
        tick_size: float = 0.05,
        atr: float | None = None,
        adv_notional: float | None = None,
        spot_price: float | None = None,
        strike_price: float | None = None,
        option_type: OptionType | None = None,
        timestamp: pd.Timestamp | str | None = None,
        bar_volume: float | None = None,
        execution_style: ExecutionStyle | str | None = None,
        **kwargs: object,
    ) -> float:
        return float(price * (self.bps / 10_000.0))


@dataclass(frozen=True)
class ATRImpactSlippage(SlippageModel):
    """Volatility & ADV participation-rate impact model for swing equities/futures.

    slippage_price = max(min_ticks * tick_size, k * ATR_14 * sqrt(notional / ADV_20))
    Falls back to `fallback_bps` if ATR or ADV is not supplied.
    """

    k: float = 0.10
    min_ticks: int = 1
    fallback_bps: float = 5.0

    def slippage_per_unit(
        self,
        *,
        segment: Segment,
        side: Side,
        price: float,
        quantity: int,
        tick_size: float = 0.05,
        atr: float | None = None,
        adv_notional: float | None = None,
        spot_price: float | None = None,
        strike_price: float | None = None,
        option_type: OptionType | None = None,
        timestamp: pd.Timestamp | str | None = None,
        bar_volume: float | None = None,
        execution_style: ExecutionStyle | str | None = None,
        **kwargs: object,
    ) -> float:
        floor_px = self.min_ticks * tick_size
        if atr is None or adv_notional is None or atr <= 0 or adv_notional <= 0:
            return float(max(floor_px, price * (self.fallback_bps / 10_000.0)))
        notional = float(price * quantity)
        impact = self.k * float(atr) * float(np.sqrt(notional / float(adv_notional)))
        return float(max(floor_px, impact))


@dataclass(frozen=True)
class OptionMoneynessSlippage(SlippageModel):
    """Moneyness-aware, tick-floored bid-ask spread slippage for NSE options.

    Avoids the common bug of applying flat 2-3 bps notional slippage to cheap
    OTM options (which unrealistically assumes <1 paise fill friction).

    Moneyness buckets based on signed OTM distance `d`:
      - ATM (`|d| <= atm_band_pct`, default +/-1% of spot): `atm_pct` of premium
      - Near-OTM (`atm_band_pct < d <= near_otm_band_pct`, 1%-4% OTM): `near_otm_pct`
      - Deep-OTM (`d > near_otm_band_pct`, >4% OTM): `deep_otm_pct`
      - ITM (`d < -atm_band_pct`): `itm_pct`
    Always floored at `min_ticks * tick_size` (default 2 ticks = Rs 0.10).
    """

    atm_pct: float = 0.0035        # 0.35% of premium (~35 bps)
    near_otm_pct: float = 0.0075   # 0.75% of premium (~75 bps)
    deep_otm_pct: float = 0.0150   # 1.50% of premium (~150 bps)
    itm_pct: float = 0.0050        # 0.50% of premium (~50 bps)
    atm_band_pct: float = 0.01     # +/-1.0% around spot
    near_otm_band_pct: float = 0.04  # 1.0% - 4.0% OTM
    min_ticks: int = 2             # Rs 0.10 floor at Rs 0.05 tick
    fallback_non_option_bps: float = 3.0

    def slippage_per_unit(
        self,
        *,
        segment: Segment,
        side: Side,
        price: float,
        quantity: int,
        tick_size: float = 0.05,
        atr: float | None = None,
        adv_notional: float | None = None,
        spot_price: float | None = None,
        strike_price: float | None = None,
        option_type: OptionType | None = None,
        timestamp: pd.Timestamp | str | None = None,
        bar_volume: float | None = None,
        execution_style: ExecutionStyle | str | None = None,
        **kwargs: object,
    ) -> float:
        if segment != Segment.OPTIONS:
            return float(price * (self.fallback_non_option_bps / 10_000.0))

        floor_px = self.min_ticks * tick_size

        if (
            spot_price is None
            or strike_price is None
            or option_type is None
            or spot_price <= 0
            or strike_price <= 0
        ):
            # Conservative default when moneyness metadata is omitted
            pct = self.near_otm_pct
        else:
            # Signed OTM distance: positive = OTM, negative = ITM
            if option_type == OptionType.CE:
                otm_dist = (strike_price - spot_price) / spot_price
            else:
                otm_dist = (spot_price - strike_price) / spot_price

            if abs(otm_dist) <= self.atm_band_pct:
                pct = self.atm_pct
            elif otm_dist > self.near_otm_band_pct:
                pct = self.deep_otm_pct
            elif otm_dist > self.atm_band_pct:
                pct = self.near_otm_pct
            else:
                pct = self.itm_pct

        # Never let slippage exceed 50% of a tiny penny-option premium on sell
        raw_slip = max(floor_px, price * pct)
        if side == Side.SELL:
            raw_slip = min(raw_slip, price * 0.50)
        return float(raw_slip)


@dataclass(frozen=True)
class MicrostructuralQueueSlippage(SlippageModel):
    """Microstructural queue-priority and time-of-day spread slippage for NSE equities, futures & options.

    Decomposes execution friction into:
    1. Time-of-day bid-ask spread:
       S(t) = max(min_ticks * tick_size, base_spread * Phi_TOD(t))
       - 09:15 - 09:30: 2.2x (Open Discovery)
       - 09:30 - 10:00: 1.4x (Morning settling)
       - 10:00 - 14:45: 1.0x (Core continuous)
       - 14:45 - 15:15: 1.2x (Pre-close / rollover positioning)
       - 15:15 - 15:30: 1.8x (Expiry settlement / close volatility)
    2. Execution Style:
       - AGGRESSIVE_CROSS: pays full half-spread + market impact
       - MIDPOINT_PEG: pays 0 spread cross + 0.5x market impact
       - PASSIVE_JOIN: pays 0 spread cross + 0.25x adverse selection impact
    3. Square-root adverse selection market impact:
       impact = impact_coef * ATR_14 * sqrt(min(1.0, order_notional / bar_notional))
       where bar_notional uses bar_volume or causal intraday fraction (ADV / 75).
    """

    base_spread_bps: float = 2.0
    impact_coef: float = 0.05
    min_ticks: int = 1
    fallback_bps: float = 3.0

    def slippage_per_unit(
        self,
        *,
        segment: Segment,
        side: Side,
        price: float,
        quantity: int,
        tick_size: float = 0.05,
        atr: float | None = None,
        adv_notional: float | None = None,
        spot_price: float | None = None,
        strike_price: float | None = None,
        option_type: OptionType | None = None,
        timestamp: pd.Timestamp | str | None = None,
        bar_volume: float | None = None,
        execution_style: ExecutionStyle | str | None = None,
        **kwargs: object,
    ) -> float:
        if execution_style is None:
            style = ExecutionStyle.AGGRESSIVE_CROSS
        elif isinstance(execution_style, str):
            style = ExecutionStyle(execution_style.lower())
        else:
            style = execution_style

        # 1. Base half-spread with Time-Of-Day U-curve multiplier
        tod_mult = get_tod_spread_multiplier(timestamp)
        base_half_spread = max(
            self.min_ticks * tick_size,
            price * (self.base_spread_bps / 10_000.0) * 0.5,
        )
        half_spread = base_half_spread * tod_mult

        if style == ExecutionStyle.AGGRESSIVE_CROSS:
            spread_cost = half_spread
            impact_factor = 1.0
            floor_px = self.min_ticks * tick_size
        elif style == ExecutionStyle.MIDPOINT_PEG:
            spread_cost = 0.0
            impact_factor = 0.5
            floor_px = 0.0
        elif style == ExecutionStyle.PASSIVE_JOIN:
            spread_cost = 0.0
            impact_factor = 0.25
            floor_px = 0.0
        else:
            spread_cost = half_spread
            impact_factor = 1.0
            floor_px = self.min_ticks * tick_size

        # 2. Square-root adverse selection impact
        order_notional = float(price * quantity)
        if atr is not None and atr > 0:
            if bar_volume is not None and bar_volume > 0:
                bar_notional = float(bar_volume * price)
            elif adv_notional is not None and adv_notional > 0:
                # 375-min NSE day has ~75 5-min bars; apply causal intraday bar ADV
                bar_notional = float(adv_notional / 75.0)
            else:
                bar_notional = None

            if bar_notional and bar_notional > 0:
                part_ratio = min(1.0, order_notional / bar_notional)
                impact = self.impact_coef * float(atr) * float(np.sqrt(part_ratio))
            else:
                impact = price * (self.fallback_bps / 10_000.0) * 0.5
        else:
            impact = price * (self.fallback_bps / 10_000.0) * 0.5

        raw_slip = max(floor_px, spread_cost + (impact * impact_factor))

        if side == Side.SELL:
            raw_slip = min(raw_slip, price * 0.50)

        return float(raw_slip)


# ---------------------------------------------------------------------------
# Transaction Cost & Option Exercise Calculators
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class CostBreakdown:
    segment: Segment
    side: Side
    price: float
    quantity: int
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
    cost_bps: float
    effective_fill_price: float
    execution_style: ExecutionStyle | None = None


@dataclass(frozen=True)
class OptionExerciseBreakdown:
    """Settlement cash flow and exercise STT for an option held through expiry."""

    option_type: OptionType
    position_side: Side        # BUY = long option holder, SELL = short option writer
    strike_price: float
    settlement_spot: float
    quantity: int
    intrinsic_per_unit: float
    is_itm: bool
    gross_settlement_cash: float  # Positive = cash received, negative = cash paid
    exercise_stt: float           # Post-Apr 2026: 0.15% on intrinsic value (long ITM only)
    net_settlement_cash: float


@dataclass(frozen=True)
class BasketLegSpec:
    """Declarative leg descriptor for `calculate_basket_costs()`."""

    segment: Segment
    side: Side
    price: float
    quantity: int
    slippage_bps: float | None = None
    tick_size: float = 0.05
    spot_price: float | None = None
    strike_price: float | None = None
    option_type: OptionType | None = None
    execution_style: ExecutionStyle | str | None = None
    label: str = ""


class NSECostCalculator:
    """Computes exact per-leg, round-trip, basket, and option-exercise NSE/Upstox costs."""

    def __init__(
        self,
        regime: CostRegime = CostRegime.CURRENT_2026,
        default_slippage_bps: float = 0.0,
        slippage_multiplier: float = 1.0,
        round_stt_to_rupee: bool = True,
        slippage_model: SlippageModel | None = None,
        brokerage_override: float | None = None,
    ) -> None:
        if slippage_multiplier < 0:
            raise ValueError("slippage_multiplier must be non-negative.")
        if default_slippage_bps < 0:
            raise ValueError("default_slippage_bps must be non-negative.")
        if brokerage_override is not None and brokerage_override < 0:
            raise ValueError("brokerage_override must be non-negative.")
        self.regime = regime
        self.default_slippage_bps = default_slippage_bps
        self.slippage_multiplier = slippage_multiplier
        self.round_stt_to_rupee = round_stt_to_rupee
        self.slippage_model = slippage_model
        self.brokerage_override = brokerage_override

    def _rates(self, segment: Segment, as_of: pd.Timestamp | str | None) -> SegmentRates:
        if self.regime == CostRegime.DATED:
            if as_of is None:
                raise ValueError("CostRegime.DATED requires `as_of` (trade date) on every cost call.")
            return rates_for_date(segment, as_of)
        return RATE_SCHEDULES[self.regime][segment]

    def calculate_leg(
        self,
        segment: Segment,
        side: Side,
        price: float,
        quantity: int,
        *,
        as_of: pd.Timestamp | str | None = None,
        timestamp: pd.Timestamp | str | None = None,
        bar_volume: float | None = None,
        execution_style: ExecutionStyle | str | None = None,
        slippage_bps: float | None = None,
        slippage_model: SlippageModel | None = None,
        apply_dp_charge: bool = True,
        tick_size: float = 0.05,
        atr: float | None = None,
        adv_notional: float | None = None,
        spot_price: float | None = None,
        strike_price: float | None = None,
        option_type: OptionType | None = None,
    ) -> CostBreakdown:
        """Compute full cost breakdown for a single executed order leg."""
        if price <= 0 or quantity <= 0:
            raise ValueError(f"price ({price}) and quantity ({quantity}) must be > 0.")
        if slippage_bps is not None and slippage_bps < 0:
            raise ValueError("slippage_bps must be non-negative.")

        eff_ts = timestamp if timestamp is not None else as_of
        rates = self._rates(segment, eff_ts)
        notional = float(price * quantity)

        # 1. Upstox brokerage
        if self.brokerage_override is not None:
            brokerage = float(self.brokerage_override)
        elif rates.brokerage_pct is None:
            brokerage = rates.brokerage_flat_cap
        else:
            brokerage = min(rates.brokerage_flat_cap, notional * rates.brokerage_pct)

        # 2. Exchange transaction (incl. IPFT) & SEBI turnover fee
        exchange_txn = notional * rates.exchange_txn
        sebi_fee = notional * rates.sebi_turnover

        # 3. Securities Transaction Tax (STT)
        stt_rate = rates.stt_buy if side == Side.BUY else rates.stt_sell
        raw_stt = notional * stt_rate
        stt = _round_half_up_rupee(raw_stt) if (self.round_stt_to_rupee and raw_stt > 0) else raw_stt

        # 4. Stamp duty (buy side only)
        stamp_duty = notional * rates.stamp_duty_buy if side == Side.BUY else 0.0

        # 5. DP charges (equity delivery sell, charged once per scrip per day)
        dp_charge = (
            rates.dp_sell_per_scrip_day
            if (segment == Segment.EQ_DELIVERY and side == Side.SELL and apply_dp_charge)
            else 0.0
        )

        # 6. 18% GST on taxable service fees
        gst = rates.gst_rate * (brokerage + exchange_txn + sebi_fee + dp_charge)

        # 7. Execution slippage (stress-scalable via slippage_multiplier)
        active_model = slippage_model or self.slippage_model
        if slippage_bps is not None:
            slip_per_unit = price * ((slippage_bps * self.slippage_multiplier) / 10_000.0)
        elif active_model is not None:
            base_unit_slip = active_model.slippage_per_unit(
                segment=segment,
                side=side,
                price=price,
                quantity=quantity,
                tick_size=tick_size,
                atr=atr,
                adv_notional=adv_notional,
                spot_price=spot_price,
                strike_price=strike_price,
                option_type=option_type,
                timestamp=eff_ts,
                bar_volume=bar_volume,
                execution_style=execution_style,
            )
            slip_per_unit = base_unit_slip * self.slippage_multiplier
            if side == Side.SELL:
                slip_per_unit = min(slip_per_unit, price * 0.99)
        else:
            slip_per_unit = price * ((self.default_slippage_bps * self.slippage_multiplier) / 10_000.0)

        slippage = float(slip_per_unit * quantity)

        statutory_and_brokerage = (
            brokerage + exchange_txn + sebi_fee + stt + stamp_duty + dp_charge + gst
        )
        total_cost = statutory_and_brokerage + slippage
        cost_bps = (total_cost / notional) * 10_000.0

        effective_fill_price = price + slip_per_unit if side == Side.BUY else max(0.0, price - slip_per_unit)

        style_enum = None
        if execution_style is not None:
            style_enum = (
                ExecutionStyle(execution_style.lower())
                if isinstance(execution_style, str)
                else execution_style
            )

        return CostBreakdown(
            segment=segment,
            side=side,
            price=price,
            quantity=quantity,
            notional=notional,
            brokerage=brokerage,
            exchange_txn=exchange_txn,
            sebi_fee=sebi_fee,
            stt=stt,
            stamp_duty=stamp_duty,
            dp_charge=dp_charge,
            gst=gst,
            slippage=slippage,
            statutory_and_brokerage=statutory_and_brokerage,
            total_cost=total_cost,
            cost_bps=cost_bps,
            effective_fill_price=effective_fill_price,
            execution_style=style_enum,
        )

    def calculate_round_trip(
        self,
        segment: Segment,
        buy_price: float,
        sell_price: float,
        quantity: int,
        *,
        as_of: pd.Timestamp | str | None = None,
        slippage_bps: float | None = None,
        slippage_model: SlippageModel | None = None,
        spot_price: float | None = None,
        strike_price: float | None = None,
        option_type: OptionType | None = None,
    ) -> dict[str, float | CostBreakdown]:
        """Compute buy + sell leg costs and round-trip break-even bps."""
        buy_leg = self.calculate_leg(
            segment,
            Side.BUY,
            buy_price,
            quantity,
            as_of=as_of,
            slippage_bps=slippage_bps,
            slippage_model=slippage_model,
            spot_price=spot_price,
            strike_price=strike_price,
            option_type=option_type,
        )
        sell_leg = self.calculate_leg(
            segment,
            Side.SELL,
            sell_price,
            quantity,
            as_of=as_of,
            slippage_bps=slippage_bps,
            slippage_model=slippage_model,
            spot_price=spot_price,
            strike_price=strike_price,
            option_type=option_type,
        )
        total_cost = buy_leg.total_cost + sell_leg.total_cost
        entry_notional = buy_leg.notional
        return {
            "buy_leg": buy_leg,
            "sell_leg": sell_leg,
            "total_statutory_and_brokerage": (
                buy_leg.statutory_and_brokerage + sell_leg.statutory_and_brokerage
            ),
            "total_slippage": buy_leg.slippage + sell_leg.slippage,
            "total_cost": total_cost,
            "breakeven_bps_on_entry": (total_cost / entry_notional) * 10_000.0,
        }

    def calculate_option_exercise(
        self,
        *,
        option_type: OptionType,
        position_side: Side,
        strike_price: float,
        settlement_spot: float,
        quantity: int,
        as_of: pd.Timestamp | str | None = None,
    ) -> OptionExerciseBreakdown:
        """Compute expiry cash settlement and post-Apr 2026 exercise STT for index options.

        - OTM (`intrinsic == 0`): expires worthless with Rs 0 brokerage, Rs 0 STT, Rs 0 slippage.
        - ITM Long (`position_side == Side.BUY`): receives `intrinsic * qty` minus
          `0.15%` exercise STT on intrinsic value (rounded half-up to nearest rupee).
        - ITM Short (`position_side == Side.SELL`): pays `intrinsic * qty` in cash; Rs 0 STT.
        """
        if strike_price <= 0 or settlement_spot <= 0 or quantity <= 0:
            raise ValueError("strike_price, settlement_spot, and quantity must be > 0.")

        if option_type == OptionType.CE:
            intrinsic = max(0.0, float(settlement_spot - strike_price))
        else:
            intrinsic = max(0.0, float(strike_price - settlement_spot))

        is_itm = intrinsic > 0.0
        intrinsic_notional = intrinsic * quantity

        if not is_itm:
            return OptionExerciseBreakdown(
                option_type=option_type,
                position_side=position_side,
                strike_price=float(strike_price),
                settlement_spot=float(settlement_spot),
                quantity=int(quantity),
                intrinsic_per_unit=0.0,
                is_itm=False,
                gross_settlement_cash=0.0,
                exercise_stt=0.0,
                net_settlement_cash=0.0,
            )

        rates = self._rates(Segment.OPTIONS, as_of)
        if position_side == Side.BUY:
            raw_stt = intrinsic_notional * rates.stt_exercise
            ex_stt = _round_half_up_rupee(raw_stt) if (self.round_stt_to_rupee and raw_stt > 0) else raw_stt
            gross_cash = intrinsic_notional
            net_cash = gross_cash - ex_stt
        else:
            ex_stt = 0.0
            gross_cash = -intrinsic_notional
            net_cash = gross_cash

        return OptionExerciseBreakdown(
            option_type=option_type,
            position_side=position_side,
            strike_price=float(strike_price),
            settlement_spot=float(settlement_spot),
            quantity=int(quantity),
            intrinsic_per_unit=intrinsic,
            is_itm=True,
            gross_settlement_cash=gross_cash,
            exercise_stt=ex_stt,
            net_settlement_cash=net_cash,
        )

    def calculate_basket_costs(
        self,
        legs: Sequence[BasketLegSpec],
        *,
        as_of: pd.Timestamp | str | None = None,
        slippage_model: SlippageModel | None = None,
    ) -> dict[str, object]:
        """Compute itemized and aggregated costs for a multi-leg order basket."""
        breakdowns: list[CostBreakdown] = []
        rows: list[dict[str, object]] = []
        for idx, leg in enumerate(legs):
            cb = self.calculate_leg(
                leg.segment,
                leg.side,
                leg.price,
                leg.quantity,
                as_of=as_of,
                slippage_bps=leg.slippage_bps,
                slippage_model=slippage_model,
                tick_size=leg.tick_size,
                spot_price=leg.spot_price,
                strike_price=leg.strike_price,
                option_type=leg.option_type,
                execution_style=leg.execution_style,
            )
            breakdowns.append(cb)
            rows.append(
                {
                    "leg": leg.label or f"leg_{idx + 1}",
                    "segment": leg.segment.value,
                    "side": leg.side.value,
                    "price": cb.price,
                    "quantity": cb.quantity,
                    "notional": cb.notional,
                    "brokerage": cb.brokerage,
                    "stt": cb.stt,
                    "exchange_txn": cb.exchange_txn,
                    "stamp_duty": cb.stamp_duty,
                    "gst": cb.gst,
                    "slippage": cb.slippage,
                    "total_cost": cb.total_cost,
                }
            )

        total_notional = sum(b.notional for b in breakdowns)
        total_stat = sum(b.statutory_and_brokerage for b in breakdowns)
        total_slip = sum(b.slippage for b in breakdowns)
        total_cost = total_stat + total_slip
        return {
            "legs": breakdowns,
            "table": pd.DataFrame(rows),
            "total_notional": total_notional,
            "total_statutory_and_brokerage": total_stat,
            "total_slippage": total_slip,
            "total_cost": total_cost,
            "blended_cost_bps": (total_cost / total_notional) * 10_000.0 if total_notional > 0 else 0.0,
        }


# ---------------------------------------------------------------------------
# Continuous Futures Stitcher & Explicit Roll Leg Generator
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class RollEvent:
    roll_date: pd.Timestamp
    old_contract: str
    new_contract: str
    old_expiry: pd.Timestamp
    new_expiry: pd.Timestamp
    old_price: float
    new_price: float
    old_lot_size: int
    new_lot_size: int
    ratio_new_over_old: float
    trigger_reason: str


@dataclass(frozen=True)
class TradeLeg:
    timestamp: pd.Timestamp
    contract: str
    side: Side
    quantity: int
    lots: int
    lot_size: int
    raw_price: float
    reason: str
    cost: CostBreakdown


@dataclass
class ContinuousFuturesResult:
    """Dual-series output separating research signals from raw execution."""
    signal_df: pd.DataFrame     # Ratio-adjusted OHLCV for indicators & returns
    execution_df: pd.DataFrame  # Raw unadjusted active contract OHLCV + metadata
    rolls: list[RollEvent]


def stitch_continuous_futures(
    contracts_df: pd.DataFrame,
    *,
    roll_rule: RollRule = RollRule.CALENDAR,
    roll_days_before_expiry: int = 3,
    roll_price_col: Literal["open", "close"] = "open",
    anchor: Literal["forward", "backward"] = "forward",
) -> ContinuousFuturesResult:
    """Stitch individual NSE futures contracts into dual signal & execution series."""
    if roll_days_before_expiry < 0:
        raise ValueError("roll_days_before_expiry must be >= 0.")
    required = {
        "date", "contract", "expiry", "lot_size",
        "open", "high", "low", "close", "volume", "open_interest",
    }
    missing = required - set(contracts_df.columns)
    if missing:
        raise ValueError(f"contracts_df missing required columns: {sorted(missing)}")

    df = contracts_df.copy()
    df["date"] = pd.to_datetime(df["date"])
    df["expiry"] = pd.to_datetime(df["expiry"])
    df = df.sort_values(["expiry", "contract", "date"]).drop_duplicates(
        subset=["contract", "date"], keep="last"
    )

    meta = (
        df[["contract", "expiry", "lot_size"]]
        .drop_duplicates(subset=["contract"])
        .sort_values(["expiry", "contract"])
        .reset_index(drop=True)
    )
    ordered_contracts = list(meta["contract"])
    if len(ordered_contracts) == 0:
        raise ValueError("contracts_df is empty.")

    by_contract: dict[str, pd.DataFrame] = {
        c: grp.set_index("date").sort_index()
        for c, grp in df.groupby("contract", sort=False)
    }

    rolls: list[RollEvent] = []
    active_segments: list[tuple[str, pd.Timestamp | None, pd.Timestamp | None]] = []

    current_start: pd.Timestamp | None = None
    for idx in range(len(ordered_contracts) - 1):
        c_old = ordered_contracts[idx]
        c_new = ordered_contracts[idx + 1]
        df_old = by_contract[c_old]
        df_new = by_contract[c_new]

        old_dates = df_old.index
        if current_start is not None:
            old_dates = old_dates[old_dates >= current_start]
        if len(old_dates) == 0:
            continue

        overlap = old_dates.intersection(df_new.index)
        if len(overlap) == 0:
            raise ValueError(
                f"No overlapping trading dates between {c_old} and {c_new} "
                "to compute a clean simultaneous roll."
            )

        cal_idx = max(0, len(old_dates) - 1 - roll_days_before_expiry)
        cal_target_date = old_dates[cal_idx]
        valid_cal = overlap[overlap >= cal_target_date]
        fallback_date = valid_cal[0] if len(valid_cal) > 0 else overlap[-1]

        roll_date = fallback_date
        reason = f"calendar_T-{roll_days_before_expiry}"

        if roll_rule == RollRule.OI_CROSSOVER:
            oi_comp = pd.DataFrame({
                "near_oi": df_old.loc[overlap, "open_interest"],
                "next_oi": df_new.loc[overlap, "open_interest"],
            })
            crossed = oi_comp.index[oi_comp["next_oi"] > oi_comp["near_oi"]]
            if len(crossed) > 0:
                signal_date = crossed[0]
                next_overlap = overlap[overlap > signal_date]
                if len(next_overlap) > 0 and next_overlap[0] < fallback_date:
                    roll_date = next_overlap[0]
                    reason = f"oi_crossover_signal_{signal_date.strftime('%Y-%m-%d')}"

        old_row = df_old.loc[roll_date]
        new_row = df_new.loc[roll_date]
        old_px = float(old_row[roll_price_col])
        new_px = float(new_row[roll_price_col])
        if old_px <= 0 or new_px <= 0:
            raise ValueError(
                f"Non-positive roll price on {roll_date}: {c_old}={old_px}, {c_new}={new_px}"
            )

        rolls.append(
            RollEvent(
                roll_date=roll_date,
                old_contract=c_old,
                new_contract=c_new,
                old_expiry=pd.Timestamp(old_row["expiry"]),
                new_expiry=pd.Timestamp(new_row["expiry"]),
                old_price=old_px,
                new_price=new_px,
                old_lot_size=int(old_row["lot_size"]),
                new_lot_size=int(new_row["lot_size"]),
                ratio_new_over_old=new_px / old_px,
                trigger_reason=reason,
            )
        )

        active_segments.append((c_old, current_start, roll_date))
        current_start = roll_date

    active_segments.append((ordered_contracts[-1], current_start, None))

    raw_frames: list[pd.DataFrame] = []
    seg_multipliers: list[float] = [1.0] * len(active_segments)

    if anchor == "forward":
        cum_factor = 1.0
        for i in range(len(rolls)):
            cum_factor *= 1.0 / rolls[i].ratio_new_over_old
            seg_multipliers[i + 1] = cum_factor
    elif anchor == "backward":
        cum_factor = 1.0
        for i in range(len(rolls) - 1, -1, -1):
            cum_factor *= rolls[i].ratio_new_over_old
            seg_multipliers[i] = cum_factor
    else:
        raise ValueError("anchor must be 'forward' or 'backward'.")

    roll_date_set = {r.roll_date for r in rolls}
    adj_frames: list[pd.DataFrame] = []

    for (contract, start_dt, end_dt), mult in zip(active_segments, seg_multipliers):
        sub = by_contract[contract].copy()
        if start_dt is not None:
            sub = sub[sub.index >= start_dt]
        if end_dt is not None:
            sub = sub[sub.index < end_dt]
        if sub.empty:
            continue

        sub = sub.reset_index()
        sub["is_roll_date"] = sub["date"].isin(roll_date_set)
        sub["adj_factor"] = mult
        raw_frames.append(sub)

        adj = sub.copy()
        for col in ("open", "high", "low", "close"):
            adj[col] = adj[col] * mult
        adj_frames.append(adj)

    execution_df = pd.concat(raw_frames, ignore_index=True).sort_values("date").reset_index(drop=True)
    signal_df = pd.concat(adj_frames, ignore_index=True).sort_values("date").reset_index(drop=True)

    return ContinuousFuturesResult(
        signal_df=signal_df,
        execution_df=execution_df,
        rolls=rolls,
    )


def generate_explicit_roll_legs(
    rolls: list[RollEvent],
    *,
    position_direction: Literal[1, -1],
    current_lots: int,
    cost_calculator: NSECostCalculator,
    slippage_bps: float | None = None,
    rebalance_notional_on_lot_change: bool = True,
) -> tuple[list[TradeLeg], float]:
    """Generate explicit EXIT-old and ENTRY-new roll legs on raw contract prices."""
    if current_lots <= 0:
        raise ValueError("current_lots must be > 0.")

    legs: list[TradeLeg] = []
    active_lots = current_lots
    total_roll_cost = 0.0

    exit_side = Side.SELL if position_direction == 1 else Side.BUY
    entry_side = Side.BUY if position_direction == 1 else Side.SELL

    for r in rolls:
        exit_qty = active_lots * r.old_lot_size
        exit_cost = cost_calculator.calculate_leg(
            Segment.FUTURES,
            exit_side,
            r.old_price,
            exit_qty,
            as_of=r.roll_date,
            slippage_bps=slippage_bps,
        )
        legs.append(
            TradeLeg(
                timestamp=r.roll_date,
                contract=r.old_contract,
                side=exit_side,
                quantity=exit_qty,
                lots=active_lots,
                lot_size=r.old_lot_size,
                raw_price=r.old_price,
                reason=f"roll_exit ({r.trigger_reason})",
                cost=exit_cost,
            )
        )

        if rebalance_notional_on_lot_change and r.new_lot_size != r.old_lot_size:
            exit_notional = exit_qty * r.old_price
            active_lots = max(1, int(np.floor(exit_notional / (r.new_price * r.new_lot_size))))

        entry_qty = active_lots * r.new_lot_size
        entry_cost = cost_calculator.calculate_leg(
            Segment.FUTURES,
            entry_side,
            r.new_price,
            entry_qty,
            as_of=r.roll_date,
            slippage_bps=slippage_bps,
        )
        legs.append(
            TradeLeg(
                timestamp=r.roll_date,
                contract=r.new_contract,
                side=entry_side,
                quantity=entry_qty,
                lots=active_lots,
                lot_size=r.new_lot_size,
                raw_price=r.new_price,
                reason=f"roll_entry ({r.trigger_reason})",
                cost=entry_cost,
            )
        )
        total_roll_cost += exit_cost.total_cost + entry_cost.total_cost

    return legs, total_roll_cost


# ---------------------------------------------------------------------------
# Verification Demo (2026 Cash, Futures, Options, Slippage & Exercise)
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    opt_slip = OptionMoneynessSlippage()
    calc_2026 = NSECostCalculator(
        regime=CostRegime.CURRENT_2026,
        slippage_model=opt_slip,
    )

    print("=== 1. NIFTY 4-Leg Iron Condor Entry Costs (Post-Apr 2026, Spot=24,000, 2 lots=150 qty) ===")
    ic_legs = [
        BasketLegSpec(Segment.OPTIONS, Side.SELL, 140.0, 150, spot_price=24000, strike_price=24000, option_type=OptionType.CE, label="Short 24000 CE (ATM)"),
        BasketLegSpec(Segment.OPTIONS, Side.SELL, 130.0, 150, spot_price=24000, strike_price=24000, option_type=OptionType.PE, label="Short 24000 PE (ATM)"),
        BasketLegSpec(Segment.OPTIONS, Side.BUY, 18.0, 150, spot_price=24000, strike_price=24600, option_type=OptionType.CE, label="Long 24600 CE (OTM Wing)"),
        BasketLegSpec(Segment.OPTIONS, Side.BUY, 16.0, 150, spot_price=24000, strike_price=23400, option_type=OptionType.PE, label="Long 23400 PE (OTM Wing)"),
    ]
    basket = calc_2026.calculate_basket_costs(ic_legs)
    print(basket["table"][["leg", "side", "price", "brokerage", "stt", "exchange_txn", "gst", "slippage", "total_cost"]].to_string(index=False))
    print(
        f"Total Basket Entry Cost: Rs {basket['total_cost']:,.2f} "
        f"(Statutory+Brok: Rs {basket['total_statutory_and_brokerage']:,.2f}, "
        f"Slippage: Rs {basket['total_slippage']:,.2f}, "
        f"Blended: {basket['blended_cost_bps']:.1f} bps on premium)"
    )

    print("\n=== 2. Option Expiry Settlement & 0.15% Exercise STT ===")
    otm = calc_2026.calculate_option_exercise(
        option_type=OptionType.CE, position_side=Side.BUY, strike_price=24600, settlement_spot=24250, quantity=150
    )
    itm_long = calc_2026.calculate_option_exercise(
        option_type=OptionType.CE, position_side=Side.BUY, strike_price=24000, settlement_spot=24250, quantity=150
    )
    itm_short = calc_2026.calculate_option_exercise(
        option_type=OptionType.CE, position_side=Side.SELL, strike_price=24000, settlement_spot=24250, quantity=150
    )
    print(f"OTM Long 24600 CE @ 24250  -> cash={otm.net_settlement_cash:,.2f}, exercise_stt={otm.exercise_stt:,.2f}")
    print(f"ITM Long 24000 CE @ 24250  -> gross={itm_long.gross_settlement_cash:,.2f}, exercise_stt={itm_long.exercise_stt:,.2f}, net={itm_long.net_settlement_cash:,.2f}")
    print(f"ITM Short 24000 CE @ 24250 -> gross={itm_short.gross_settlement_cash:,.2f}, exercise_stt={itm_short.exercise_stt:,.2f}, net={itm_short.net_settlement_cash:,.2f}")
