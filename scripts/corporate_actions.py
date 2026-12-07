"""Automated NSE Corporate Actions & Total Return Index (TRI) Engine.

Handles parsing, caching, and causal adjustment for:
1. Benchmark Total Return Index (TRI) series with ex-date cash dividend reinvestment.
2. Split and bonus share-multiplier adjustments.
3. Event-driven portfolio cash dividend credits (preserving exact rupee ledger reconciliation).
4. Jump-detection cross-referencing to suppress false-positive causality alarms on legitimate ex-dates.
"""

from __future__ import annotations

import re
from collections.abc import Sequence
from dataclasses import dataclass
from enum import Enum
from pathlib import Path

import pandas as pd


class CorporateActionType(str, Enum):
    DIVIDEND = "dividend"
    SPLIT = "split"
    BONUS = "bonus"
    RIGHTS = "rights"
    DEMERGER = "demerger"
    OTHER = "other"


@dataclass(frozen=True)
class CorporateActionRecord:
    symbol: str
    ex_date: pd.Timestamp
    action_type: CorporateActionType
    cash_amount: float = 0.0
    ratio_multiplier: float = 1.0  # e.g. 2.0 for 1:1 bonus or 10-to-5 split
    purpose: str = ""
    record_date: pd.Timestamp | None = None

    def __post_init__(self) -> None:
        ex_ts = pd.to_datetime(self.ex_date)
        if ex_ts.tzinfo is not None:
            ex_ts = ex_ts.tz_localize(None)
        object.__setattr__(self, "ex_date", ex_ts.normalize())
        if self.record_date is not None:
            rec_ts = pd.to_datetime(self.record_date)
            if rec_ts.tzinfo is not None:
                rec_ts = rec_ts.tz_localize(None)
            object.__setattr__(self, "record_date", rec_ts.normalize())


def parse_nse_purpose(purpose_text: str) -> tuple[CorporateActionType, float, float]:
    """Parse standard NSE purpose string into (action_type, cash_amount, ratio_multiplier).

    Examples:
        - "DIVIDEND - RS 12.50 PER SHARE" -> (DIVIDEND, 12.50, 1.0)
        - "INTERIM DIVIDEND - RS 28/- PER SHARE" -> (DIVIDEND, 28.0, 1.0)
        - "BONUS 1:1" -> (BONUS, 0.0, 2.0) [1 existing + 1 bonus = 2]
        - "BONUS 1:2" -> (BONUS, 0.0, 1.5) [2 existing + 1 bonus = 3 / 2 = 1.5]
        - "SPLIT RS 10 TO RS 1" -> (SPLIT, 0.0, 10.0)
        - "SUB-DIVISION FROM RS 10/- TO RE 1/-" -> (SPLIT, 0.0, 10.0)
    """
    txt = purpose_text.upper().strip()

    # 1. Dividend
    if "DIVIDEND" in txt:
        # Match "RS 12.50" or "RS. 12.50" or "RS 12/-"
        m = re.search(r"RS\.?\s*([0-9]+(?:\.[0-9]+)?)(?:/-)?", txt)
        if m:
            cash = float(m.group(1))
            return CorporateActionType.DIVIDEND, cash, 1.0
        # Check percentage-based dividend: e.g. "DIVIDEND 150%" -> requires face value, default 0 if missing
        m_pct = re.search(r"([0-9]+(?:\.[0-9]+)?)\s*%", txt)
        if m_pct:
            # Fallback assuming standard Rs 10 face value unless specified
            pct = float(m_pct.group(1))
            return CorporateActionType.DIVIDEND, pct * 0.10, 1.0
        return CorporateActionType.DIVIDEND, 0.0, 1.0

    # 2. Bonus
    if "BONUS" in txt:
        m = re.search(r"BONUS\s*([0-9]+)\s*:\s*([0-9]+)", txt)
        if m:
            bonus_shares = float(m.group(1))
            existing_shares = float(m.group(2))
            if existing_shares <= 0:
                return CorporateActionType.BONUS, 0.0, 1.0
            mult = (existing_shares + bonus_shares) / existing_shares
            return CorporateActionType.BONUS, 0.0, mult
        return CorporateActionType.BONUS, 0.0, 2.0

    # 3. Split / Sub-division
    if "SPLIT" in txt or "SUB-DIVISION" in txt or "SUB DIVISION" in txt:
        m = re.search(r"(?:FROM\s+)?RS\.?\s*([0-9]+(?:\.[0-9]+)?)\s*(?:/-)?\s*(?:TO)?\s*(?:RS\.?|RE\.?)\s*([0-9]+(?:\.[0-9]+)?)", txt)
        if m:
            old_face = float(m.group(1))
            new_face = float(m.group(2))
            mult = old_face / max(new_face, 1e-4)
            return CorporateActionType.SPLIT, 0.0, mult
        return CorporateActionType.SPLIT, 0.0, 1.0

    # 4. Rights
    if "RIGHTS" in txt:
        return CorporateActionType.RIGHTS, 0.0, 1.0

    # 5. Demerger
    if "DEMERGER" in txt:
        return CorporateActionType.DEMERGER, 0.0, 1.0

    return CorporateActionType.OTHER, 0.0, 1.0


class CorporateActionLedger:
    """In-memory and Parquet-backed ledger of NSE corporate actions."""

    def __init__(self, records: Sequence[CorporateActionRecord] | None = None) -> None:
        self._records: list[CorporateActionRecord] = list(records or [])

    @property
    def records(self) -> list[CorporateActionRecord]:
        return list(self._records)

    def add_record(self, record: CorporateActionRecord) -> None:
        self._records.append(record)

    @classmethod
    def from_dataframe(cls, df: pd.DataFrame) -> CorporateActionLedger:
        """Construct ledger from DataFrame with columns: symbol, ex_date, purpose (or action_type, cash_amount)."""
        recs = []
        for _, row in df.iterrows():
            sym = str(row["symbol"]).upper().strip()
            dt = pd.to_datetime(row["ex_date"]).normalize()
            purpose = str(row.get("purpose", ""))

            if "action_type" in row and pd.notna(row["action_type"]):
                atype = CorporateActionType(str(row["action_type"]).lower())
                cash = float(row.get("cash_amount", 0.0))
                mult = float(row.get("ratio_multiplier", 1.0))
            else:
                atype, cash, mult = parse_nse_purpose(purpose)

            rec_dt = pd.to_datetime(row["record_date"]).normalize() if ("record_date" in row and pd.notna(row["record_date"])) else None
            recs.append(CorporateActionRecord(
                symbol=sym,
                ex_date=dt,
                action_type=atype,
                cash_amount=cash,
                ratio_multiplier=mult,
                purpose=purpose,
                record_date=rec_dt,
            ))
        return cls(recs)

    def to_dataframe(self) -> pd.DataFrame:
        if not self._records:
            return pd.DataFrame(columns=["symbol", "ex_date", "action_type", "cash_amount", "ratio_multiplier", "purpose", "record_date"])
        rows = [
            {
                "symbol": r.symbol,
                "ex_date": r.ex_date,
                "action_type": r.action_type.value,
                "cash_amount": r.cash_amount,
                "ratio_multiplier": r.ratio_multiplier,
                "purpose": r.purpose,
                "record_date": r.record_date,
            }
            for r in self._records
        ]
        return pd.DataFrame(rows).sort_values(["symbol", "ex_date"]).reset_index(drop=True)

    def save_parquet(self, path: str | Path) -> None:
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        self.to_dataframe().to_parquet(p, index=False)

    @classmethod
    def load_parquet(cls, path: str | Path) -> CorporateActionLedger:
        df = pd.read_parquet(path)
        return cls.from_dataframe(df)

    def get_actions(
        self,
        symbol: str,
        start_date: pd.Timestamp | str | None = None,
        end_date: pd.Timestamp | str | None = None,
    ) -> list[CorporateActionRecord]:
        sym = symbol.upper().strip()
        start = pd.to_datetime(start_date).normalize() if start_date is not None else None
        end = pd.to_datetime(end_date).normalize() if end_date is not None else None

        res = []
        for r in self._records:
            if r.symbol == sym:
                if start is not None and r.ex_date < start:
                    continue
                if end is not None and r.ex_date > end:
                    continue
                res.append(r)
        return sorted(res, key=lambda x: x.ex_date)


def compute_benchmark_tri(
    price_df: pd.DataFrame,
    corporate_actions: CorporateActionLedger | Sequence[CorporateActionRecord] | None = None,
    *,
    initial_tri: float = 1000.0,
    price_col: str = "close",
    date_col: str = "date",
    symbol_col: str = "symbol",
) -> pd.DataFrame:
    """Compute strictly causal Total Return Index (TRI) series for benchmark buy-and-hold.

    On cash dividend ex-date t, reinvests dividend into index level:
        TRI_t = TRI_{t-1} * (Price_t + Dividend_t) / Price_{t-1}
    For non-dividend days:
        TRI_t = TRI_{t-1} * (Price_t / Price_{t-1})
    """
    df = price_df.copy()
    if df.empty:
        df["tri_close"] = pd.Series(dtype="float64")
        return df
    df[date_col] = pd.to_datetime(df[date_col]).dt.tz_localize(None).dt.normalize()
    df = df.sort_values(date_col).reset_index(drop=True)

    sym = str(df[symbol_col].iloc[0]).upper() if symbol_col in df.columns else "BENCHMARK"
    actions = corporate_actions.get_actions(sym) if isinstance(corporate_actions, CorporateActionLedger) else list(corporate_actions or [])

    div_by_date: dict[pd.Timestamp, float] = {}
    for a in actions:
        if a.action_type == CorporateActionType.DIVIDEND and a.cash_amount > 0:
            div_by_date[a.ex_date] = div_by_date.get(a.ex_date, 0.0) + float(a.cash_amount)

    tri_vals = [initial_tri]
    closes = df[price_col].to_numpy(dtype=float)
    dates = df[date_col].to_numpy()

    for i in range(1, len(df)):
        dt = pd.Timestamp(dates[i])
        prev_p = closes[i - 1]
        cur_p = closes[i]
        div = div_by_date.get(dt, 0.0)

        if prev_p <= 0:
            growth = 1.0
        else:
            growth = (cur_p + div) / prev_p

        tri_vals.append(tri_vals[-1] * growth)

    df["tri_close"] = tri_vals
    return df
