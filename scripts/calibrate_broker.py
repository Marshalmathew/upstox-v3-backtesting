"""Live Upstox Brokerage & Margin Calibration Utility.

Implements Milestone 4.1 live broker sanity checking against:
- `GET /v2/charges/brokerage` (compares every statutory fee component against
  local `NSECostCalculator(CostRegime.CURRENT_2026)`).
- `POST /v2/charges/margin` (compares live SPAN + Exposure + spread hedge benefit
  against local `NSEMarginModel`).

Use this after NSE exchange circulars, SEBI margin updates, or Union Budget STT
revisions to catch silent fee/margin drift before running new backtests.
"""

from __future__ import annotations

import argparse
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

import pandas as pd

try:
    from resolve_contracts import UpstoxAPIError, UpstoxHTTPClient
except ImportError:
    UpstoxHTTPClient = Any  # type: ignore[misc,assignment]
    UpstoxAPIError = RuntimeError  # type: ignore[misc,assignment]

from nse_costs_and_rolls import (
    CostBreakdown,
    CostRegime,
    NSECostCalculator,
    Segment,
    Side,
)

SEGMENT_TO_UPSTOX_PRODUCT: dict[Segment, str] = {
    Segment.EQ_DELIVERY: "D",
    Segment.EQ_INTRADAY: "I",
    Segment.FUTURES: "D",
    Segment.OPTIONS: "D",
}


@dataclass(frozen=True)
class BrokerageCalibrationResult:
    segment: Segment
    side: Side
    instrument_key: str
    price: float
    quantity: int
    local_total_statutory: float
    live_total_statutory: float
    abs_diff_inr: float
    diff_bps: float
    within_tolerance: bool
    comparison_table: pd.DataFrame


@dataclass(frozen=True)
class MarginCalibrationResult:
    n_legs: int
    live_required_margin: float
    live_final_margin: float
    live_hedge_benefit_inr: float
    live_hedge_benefit_pct: float
    local_estimated_margin: float
    abs_diff_inr: float
    rel_diff_pct: float
    within_tolerance: bool
    recommended_margin_note: str


class UpstoxBrokerCalibrator:
    """Verifies local NSE cost & margin parameters against live Upstox Charges APIs."""

    def __init__(
        self,
        client: UpstoxHTTPClient,
        *,
        cost_calculator: NSECostCalculator | None = None,
    ) -> None:
        self.client = client
        self.cost_calculator = cost_calculator or NSECostCalculator(
            regime=CostRegime.CURRENT_2026,
            default_slippage_bps=0.0,
        )

    # ------------------------------------------------------------------
    # Upstox API Calls (GET /v2/charges/brokerage & POST /v2/charges/margin)
    # ------------------------------------------------------------------

    def fetch_live_brokerage(
        self,
        *,
        instrument_token: str,
        quantity: int,
        product: str,
        transaction_type: str,
        price: float,
    ) -> dict[str, Any]:
        """Call Upstox `GET /v2/charges/brokerage`."""
        return self.client.get_json(
            "/v2/charges/brokerage",
            params={
                "instrument_token": instrument_token,
                "quantity": int(quantity),
                "product": product.upper(),
                "transaction_type": transaction_type.upper(),
                "price": float(price),
            },
        )

    def fetch_live_margin(
        self,
        instruments: Sequence[dict[str, Any]],
    ) -> dict[str, Any]:
        """Call Upstox `POST /v2/charges/margin` using the shared rate-limited session."""
        if not instruments:
            raise ValueError("instruments list must not be empty.")
        payload = {"instruments": list(instruments)}

        # Support custom post_json on mocked/extended clients cleanly
        if hasattr(self.client, "post_json"):
            return self.client.post_json("/v2/charges/margin", json_body=payload)

        url = f"{self.client.base_url}/v2/charges/margin"
        max_retries = getattr(self.client, "max_retries", 2)
        for attempt in range(max_retries + 1):
            self.client.rate_limiter.acquire()
            resp = self.client.session.post(
                url,
                json=payload,
                timeout=self.client.timeout_sec,
            )
            if resp.status_code == 200:
                body = resp.json()
                if isinstance(body, dict) and body.get("status") == "error":
                    raise UpstoxAPIError(f"Upstox margin API error: {body}", status_code=200)
                return body
            if resp.status_code in (429, 500, 502, 503, 504) and attempt < max_retries and hasattr(self.client, "_backoff_sleep"):
                self.client._backoff_sleep(attempt, retry_after=resp.headers.get("Retry-After"))
                continue
            raise UpstoxAPIError(
                f"HTTP {resp.status_code} calling /v2/charges/margin: {resp.text[:300]}",
                status_code=resp.status_code,
            )
        raise UpstoxAPIError("Exhausted retries calling /v2/charges/margin")

    # ------------------------------------------------------------------
    # Parsers & Local-vs-Live Comparisons
    # ------------------------------------------------------------------

    @staticmethod
    def parse_live_brokerage_charges(payload: dict[str, Any]) -> dict[str, float]:
        """Normalize Upstox `/v2/charges/brokerage` JSON into flat INR components."""
        charges = ((payload.get("data") or {}).get("charges")) or {}
        taxes = charges.get("taxes") or {}
        other = charges.get("other_taxes") or {}
        dp_plan = charges.get("dp_plan") or {}

        brokerage = float(charges.get("brokerage", 0.0) or 0.0)
        stt = float(taxes.get("stt", 0.0) or 0.0)
        gst = float(taxes.get("gst", 0.0) or 0.0)
        stamp_duty = float(taxes.get("stamp_duty", 0.0) or 0.0)

        # Combine NSE transaction + clearing + IPFT (Upstox may split IPFT separately)
        exchange_txn = (
            float(other.get("transaction", 0.0) or 0.0)
            + float(other.get("clearing", 0.0) or 0.0)
            + float(other.get("ipft", 0.0) or 0.0)
        )
        sebi_fee = float(other.get("sebi_turnover", 0.0) or 0.0)
        dp_charge = float(dp_plan.get("min_expense", 0.0) or 0.0)
        api_total = float(charges.get("total", 0.0) or 0.0)

        computed_sum = brokerage + exchange_txn + sebi_fee + stt + stamp_duty + gst + dp_charge
        return {
            "brokerage": brokerage,
            "exchange_txn": exchange_txn,
            "sebi_fee": sebi_fee,
            "stt": stt,
            "stamp_duty": stamp_duty,
            "dp_charge": dp_charge,
            "gst": gst,
            "total": api_total if api_total > 0 else computed_sum,
        }

    def compare_leg_costs(
        self,
        *,
        segment: Segment,
        side: Side,
        instrument_key: str,
        price: float,
        quantity: int,
        product: str | None = None,
        tolerance_inr: float = 2.0,
        tolerance_bps: float = 0.50,
    ) -> BrokerageCalibrationResult:
        """Compare local 2026 statutory calculation against live Upstox brokerage API."""
        prod_code = product or SEGMENT_TO_UPSTOX_PRODUCT[segment]
        live_payload = self.fetch_live_brokerage(
            instrument_token=instrument_key,
            quantity=quantity,
            product=prod_code,
            transaction_type=side.value,
            price=price,
        )
        live = self.parse_live_brokerage_charges(live_payload)

        # Note: Upstox `/v2/charges/brokerage` excludes CDSL DP debit unless dp_plan returned
        apply_dp = live["dp_charge"] > 0.0
        local: CostBreakdown = self.cost_calculator.calculate_leg(
            segment=segment,
            side=side,
            price=price,
            quantity=quantity,
            slippage_bps=0.0,
            apply_dp_charge=apply_dp,
        )

        rows = [
            ("brokerage", local.brokerage, live["brokerage"]),
            ("exchange_txn_incl_ipft", local.exchange_txn, live["exchange_txn"]),
            ("sebi_fee", local.sebi_fee, live["sebi_fee"]),
            ("stt", local.stt, live["stt"]),
            ("stamp_duty", local.stamp_duty, live["stamp_duty"]),
            ("dp_charge", local.dp_charge, live["dp_charge"]),
            ("gst", local.gst, live["gst"]),
            ("TOTAL_STATUTORY", local.statutory_and_brokerage, live["total"]),
        ]
        comp_df = pd.DataFrame(
            [
                {
                    "component": name,
                    "local_inr": round(l_val, 4),
                    "live_upstox_inr": round(r_val, 4),
                    "diff_inr": round(l_val - r_val, 4),
                }
                for name, l_val, r_val in rows
            ]
        )

        abs_diff = abs(local.statutory_and_brokerage - live["total"])
        notional = float(price * quantity)
        diff_bps = (abs_diff / notional) * 10_000.0 if notional > 0 else 0.0
        ok = bool(abs_diff <= tolerance_inr or diff_bps <= tolerance_bps)

        return BrokerageCalibrationResult(
            segment=segment,
            side=side,
            instrument_key=instrument_key,
            price=price,
            quantity=quantity,
            local_total_statutory=local.statutory_and_brokerage,
            live_total_statutory=live["total"],
            abs_diff_inr=abs_diff,
            diff_bps=diff_bps,
            within_tolerance=ok,
            comparison_table=comp_df,
        )

    def compare_basket_margin(
        self,
        *,
        instruments: Sequence[dict[str, Any]],
        local_estimated_margin: float,
        rel_tolerance_pct: float = 15.0,
    ) -> MarginCalibrationResult:
        """Compare live Upstox basket margin (and hedge benefit) against local model."""
        payload = self.fetch_live_margin(instruments)
        data = payload.get("data") or {}
        req_margin = float(data.get("required_margin", 0.0) or 0.0)
        final_margin = float(data.get("final_margin", req_margin) or req_margin)

        hedge_benefit = max(0.0, req_margin - final_margin)
        hedge_pct = (hedge_benefit / req_margin * 100.0) if req_margin > 0 else 0.0

        abs_diff = abs(local_estimated_margin - final_margin)
        if final_margin > 0:
            rel_diff = abs_diff / final_margin * 100.0
        elif local_estimated_margin > 0:
            rel_diff = 100.0
        else:
            rel_diff = 0.0
        ok = bool(rel_diff <= rel_tolerance_pct)

        if ok:
            note = (
                f"Local margin estimate (Rs {local_estimated_margin:,.0f}) aligns within "
                f"{rel_diff:.1f}% of live Upstox final_margin (Rs {final_margin:,.0f})."
            )
        else:
            direction = "overstates" if local_estimated_margin > final_margin else "understates"
            note = (
                f"DRIFT WARNING: Local model {direction} margin by {rel_diff:.1f}% "
                f"(local Rs {local_estimated_margin:,.0f} vs live Rs {final_margin:,.0f}; "
                f"observed live hedge benefit = {hedge_pct:.1f}%). Consider tuning NSEMarginModel."
            )

        return MarginCalibrationResult(
            n_legs=len(instruments),
            live_required_margin=req_margin,
            live_final_margin=final_margin,
            live_hedge_benefit_inr=hedge_benefit,
            live_hedge_benefit_pct=hedge_pct,
            local_estimated_margin=float(local_estimated_margin),
            abs_diff_inr=abs_diff,
            rel_diff_pct=rel_diff,
            within_tolerance=ok,
            recommended_margin_note=note,
        )


# ---------------------------------------------------------------------------
# CLI Entrypoint
# ---------------------------------------------------------------------------

def _build_cli() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="Calibrate local 2026 NSE cost/margin models against live Upstox Charges APIs."
    )
    p.add_argument("--instrument-key", required=True, help="e.g. NSE_EQ|INE002A01018 or active NSE_FO key")
    p.add_argument("--segment", choices=[s.value for s in Segment], default=Segment.FUTURES.value)
    p.add_argument("--side", choices=[s.value for s in Side], default=Side.SELL.value)
    p.add_argument("--price", type=float, required=True, help="Reference order price (INR)")
    p.add_argument("--quantity", type=int, required=True, help="Order quantity (shares or lot multiple)")
    return p


if __name__ == "__main__":
    args = _build_cli().parse_args()
    client = UpstoxHTTPClient()
    cal = UpstoxBrokerCalibrator(client)
    res = cal.compare_leg_costs(
        segment=Segment(args.segment),
        side=Side(args.side),
        instrument_key=args.instrument_key,
        price=args.price,
        quantity=args.quantity,
    )
    status = "PASS" if res.within_tolerance else "DRIFT DETECTED"
    print(f"=== Upstox Live Brokerage Calibration [{status}] ===")
    print(res.comparison_table.to_string(index=False))
    print(
        f"\nLocal Statutory: Rs {res.local_total_statutory:,.2f} | "
        f"Live Upstox: Rs {res.live_total_statutory:,.2f} | "
        f"Diff: Rs {res.abs_diff_inr:,.2f} ({res.diff_bps:.2f} bps)"
    )
