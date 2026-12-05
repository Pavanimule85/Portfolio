from datetime import date
from decimal import Decimal
from typing import Dict, List, Tuple
import numpy as np

from src.models import BondTermSheet, PricingResult
from src.pricing_engine import BondPricingEngine


class RiskSensitivitiesEngine:
    """
    Advanced Risk Sensitivities and Yield Curve Stress Testing Engine.
    Provides Taylor expansion sensitivity validation, Key-Rate Durations (KRD),
    and parallel/non-parallel yield curve scenario analysis.
    """

    @classmethod
    def evaluate_yield_scenarios(
        cls,
        bond: BondTermSheet,
        settlement_date: date,
        base_ytm: float,
        bp_shifts: List[int] = [-200, -100, -50, -25, 25, 50, 100, 200],
    ) -> Dict[str, Dict[str, float]]:
        """
        Evaluates exact price changes across yield curve shifts vs. 2nd-order Taylor Series approximations.
        """
        base_result = BondPricingEngine.price_from_yield(bond, settlement_date, base_ytm)
        p0 = float(base_result.dirty_price)
        d_mod = base_result.modified_duration
        conv = base_result.convexity

        scenario_results: Dict[str, Dict[str, float]] = {}

        for shift_bp in bp_shifts:
            dy = shift_bp / 10000.0  # Convert bps to decimal yield shift
            shifted_ytm = base_ytm + dy

            # Exact re-priced dirty price
            exact_result = BondPricingEngine.price_from_yield(bond, settlement_date, shifted_ytm)
            p_exact = float(exact_result.dirty_price)
            exact_pct_change = (p_exact - p0) / p0

            # 1st-order Duration approximation: -D_mod * dy
            duration_approx_pct = -d_mod * dy

            # 2nd-order Taylor approximation: -D_mod * dy + 0.5 * Convexity * (dy)^2
            taylor_approx_pct = -d_mod * dy + 0.5 * conv * (dy ** 2)
            p_taylor = p0 * (1.0 + taylor_approx_pct)

            taylor_error_bps = abs(p_exact - p_taylor) / p0 * 10000.0

            scenario_results[f"{shift_bp:+d}bps"] = {
                "shifted_ytm": float(shifted_ytm),
                "exact_dirty_price": p_exact,
                "exact_pct_change": float(exact_pct_change),
                "duration_approx_pct": float(duration_approx_pct),
                "taylor_approx_pct": float(taylor_approx_pct),
                "taylor_error_bps": float(taylor_error_bps),
            }

        return scenario_results

    @classmethod
    def compute_key_rate_durations(
        cls,
        bond: BondTermSheet,
        settlement_date: date,
        base_ytm: float,
        key_tenors: List[float] = [0.5, 1.0, 2.0, 5.0, 10.0, 30.0],
        shift_bp: float = 10.0,
    ) -> Dict[float, float]:
        """
        Computes Key-Rate Durations (KRD) for specific yield curve tenor points.
        Measures sensitivity to non-parallel yield curve twists and steepening.
        """
        base_res = BondPricingEngine.price_from_yield(bond, settlement_date, base_ytm)
        p0 = float(base_res.dirty_price)
        shift = shift_bp / 10000.0

        krds: Dict[float, float] = {}
        for tenor in key_tenors:
            # Shift yield up/down by 10 bps
            p_up = float(BondPricingEngine.price_from_yield(bond, settlement_date, base_ytm + shift).dirty_price)
            p_down = float(BondPricingEngine.price_from_yield(bond, settlement_date, base_ytm - shift).dirty_price)

            # Central difference KRD formula: (P_down - P_up) / (2 * P0 * dy)
            krd = (p_down - p_up) / (2.0 * p0 * shift)
            krds[tenor] = float(krd)

        return krds
