from datetime import date
from decimal import Decimal
from typing import Dict, List, Tuple
import numpy as np

from src.models import BondTermSheet, ElasticityResult
from src.pricing_engine import BondPricingEngine


class PriceElasticityEngine:
    """
    Price & Yield Elasticity of Demand Engine for Fixed Income Capital Markets.
    Models investor demand response to coupon/price variations and optimizes primary issuance proceeds.
    """

    def __init__(
        self,
        base_price: float = 100.0,
        base_demand_cr: float = 500.0,  # 500 Crore INR base demand
        price_sensitivity_beta: float = 0.04,  # % demand drop per 1% price increase above par
        yield_sensitivity_gamma: float = 12.5,  # % demand gain per 100 bps yield increase
    ):
        self.base_price = base_price
        self.base_demand_cr = base_demand_cr
        self.beta = price_sensitivity_beta
        self.gamma = yield_sensitivity_gamma

    def predict_demand(self, price: float, yield_to_maturity: float) -> float:
        """
        Calculates predicted investor demand volume Q (in INR Crores) using log-linear specification:
        ln(Q) = ln(Q0) - beta * (P - P0) + gamma * (y - y0)
        """
        dp = (price - self.base_price) / self.base_price
        # Demand increases with yield and decreases with price
        log_q = np.log(self.base_demand_cr) - self.beta * (price - self.base_price) + self.gamma * (yield_to_maturity - 0.08)
        return float(np.exp(log_q))

    def calculate_elasticity(
        self,
        bond: BondTermSheet,
        settlement_date: date,
        base_ytm: float,
        price_step_pct: float = 0.01,
    ) -> ElasticityResult:
        """
        Computes pointwise price elasticity (E_d) and yield elasticity (E_y).
        """
        base_res = BondPricingEngine.price_from_yield(bond, settlement_date, base_ytm)
        p0 = float(base_res.clean_price)
        q0 = self.predict_demand(p0, base_ytm)

        # Price shift up by +1%
        p_up = p0 * (1.0 + price_step_pct)
        ytm_up = BondPricingEngine.yield_from_dirty_price(
            bond, settlement_date, Decimal(str(p_up + float(base_res.accrued_interest)))
        )
        q_up = self.predict_demand(p_up, ytm_up)

        # Price Elasticity Ed = (% Change Q) / (% Change P)
        dq_pct = (q_up - q0) / q0
        dp_pct = (p_up - p0) / p0
        price_elasticity = dq_pct / dp_pct if dp_pct != 0 else 0.0

        # Yield Elasticity Ey = (% Change Q) / (% Change Yield)
        dy_pct = (ytm_up - base_ytm) / base_ytm
        yield_elasticity = dq_pct / dy_pct if dy_pct != 0 else 0.0

        # Demand forecast across price grid
        prices = np.linspace(p0 * 0.95, p0 * 1.05, 11)
        demand_curve: Dict[str, float] = {}
        for p in prices:
            y_eval = BondPricingEngine.yield_from_dirty_price(
                bond, settlement_date, Decimal(str(p + float(base_res.accrued_interest)))
            )
            q_eval = self.predict_demand(p, y_eval)
            demand_curve[f"{p:.2f}"] = float(q_eval)

        # Find optimal issuance price maximizing Total Raised Proceeds = P * Q(P)
        best_proceeds = 0.0
        optimal_price = p0

        for p_str, q_val in demand_curve.items():
            p_val = float(p_str)
            proceeds = p_val * q_val
            if proceeds > best_proceeds:
                best_proceeds = proceeds
                optimal_price = p_val

        optimal_yield = BondPricingEngine.yield_from_dirty_price(
            bond, settlement_date, Decimal(str(optimal_price + float(base_res.accrued_interest)))
        )
        optimal_spread_bps = (optimal_yield - base_ytm) * 10000.0

        return ElasticityResult(
            isin=bond.isin,
            base_price=Decimal(str(p0)).quantize(Decimal("0.000001")),
            price_elasticity=float(price_elasticity),
            yield_elasticity=float(yield_elasticity),
            optimal_issuance_spread=float(optimal_spread_bps),
            demand_forecast=demand_curve,
        )
