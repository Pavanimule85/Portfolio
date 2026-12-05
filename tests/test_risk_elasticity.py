"""
Unit & Invariant tests for Risk Sensitivities (Duration/Convexity/KRD)
and Price Elasticity of Demand.
"""
import pytest
from datetime import date
from decimal import Decimal

from src.models import BondTermSheet, DayCountConvention, CouponFrequency
from src.pricing_engine import BondPricingEngine
from src.risk_sensitivities import RiskSensitivitiesEngine
from src.elasticity import PriceElasticityEngine


def make_bond(**kwargs) -> BondTermSheet:
    base = dict(
        isin="INE000TEST01",
        name="Test Bond",
        issue_date=date(2023, 1, 10),
        maturity_date=date(2033, 1, 10),
        coupon_rate=Decimal("0.0825"),
        face_value=Decimal("1000.00"),
        coupon_frequency=CouponFrequency.SEMI_ANNUAL,
        day_count=DayCountConvention.ACTUAL_ACTUAL_ICMA,
    )
    base.update(kwargs)
    return BondTermSheet(**base)


class TestDurationInvariants:
    def test_duration_matches_analytical_bullet(self):
        bond = make_bond()
        settlement = date(2024, 1, 10)
        res = BondPricingEngine.price_from_yield(bond, settlement, 0.075)
        assert res.modified_duration == pytest.approx(
            res.macaulay_duration / (1.0 + 0.075 / 2), rel=1e-6
        )

    def test_macaulay_duration_bounded_by_maturity(self):
        bond = make_bond()
        res = BondPricingEngine.price_from_yield(bond, date(2024, 1, 10), 0.075)
        assert 0 < res.macaulay_duration < 9.0

    def test_zero_coupon_macaulay_near_maturity(self):
        # Zero-coupon bond: Macaulay duration is close to remaining maturity
        bond = make_bond(
            coupon_rate=Decimal("0.0"),
            coupon_frequency=CouponFrequency.ZERO_COUPON,
            issue_date=date(2024, 1, 1),
            maturity_date=date(2034, 1, 1),
        )
        res = BondPricingEngine.price_from_yield(bond, date(2024, 1, 1), 0.07)
        # Due to year-fraction calculation from exact dates, result is slightly under 10
        assert 9.9 < res.macaulay_duration < 10.01

    def test_dv01_scales_with_face_value(self):
        bond1 = make_bond(face_value=Decimal("1000"))
        bond2 = make_bond(face_value=Decimal("2000"))
        r1 = BondPricingEngine.price_from_yield(bond1, date(2024, 4, 10), 0.075)
        r2 = BondPricingEngine.price_from_yield(bond2, date(2024, 4, 10), 0.075)
        assert abs(float(r2.dv01) - float(r1.dv01) * 2) < 0.01


class TestConvexityInvariants:
    def test_convexity_positive_for_all_bonds(self):
        bonds = [
            make_bond(coupon_rate=Decimal("0.02")),
            make_bond(coupon_rate=Decimal("0.06")),
            make_bond(coupon_rate=Decimal("0.12")),
        ]
        for bond in bonds:
            res = BondPricingEngine.price_from_yield(bond, date(2024, 4, 10), 0.075)
            assert res.convexity > 0

    def test_taylor_second_order_approximation_accuracy(self):
        bond = make_bond()
        settlement = date(2024, 4, 10)
        scenarios = RiskSensitivitiesEngine.evaluate_yield_scenarios(
            bond, settlement, 0.075, bp_shifts=[-50, 50]
        )
        for key, val in scenarios.items():
            assert val["taylor_error_bps"] < 1.0, f"Taylor expansion error exceeded 1 bp for {key}"

    def test_parallel_shift_scenario_direction(self):
        bond = make_bond()
        scenarios = RiskSensitivitiesEngine.evaluate_yield_scenarios(
            bond, date(2024, 4, 10), 0.075, bp_shifts=[-100, 100]
        )
        assert scenarios["+100bps"]["exact_pct_change"] < 0
        assert scenarios["-100bps"]["exact_pct_change"] > 0


class TestKeyRateDurations:
    def test_krd_returns_dict(self):
        bond = make_bond()
        krds = RiskSensitivitiesEngine.compute_key_rate_durations(bond, date(2024, 4, 10), 0.075)
        assert isinstance(krds, dict)
        assert 0.5 in krds
        assert 30.0 in krds

    def test_krd_values_positive(self):
        bond = make_bond()
        krds = RiskSensitivitiesEngine.compute_key_rate_durations(bond, date(2024, 4, 10), 0.075)
        for tenor, krd in krds.items():
            assert krd >= 0, f"KRD at tenor {tenor} should not be negative"


class TestPriceElasticity:
    def test_demand_decreases_with_price(self):
        engine = PriceElasticityEngine()
        q_low = engine.predict_demand(95.0, 0.075)
        q_high = engine.predict_demand(105.0, 0.075)
        assert q_high < q_low

    def test_demand_increases_with_yield(self):
        engine = PriceElasticityEngine()
        q_low = engine.predict_demand(100.0, 0.05)
        q_high = engine.predict_demand(100.0, 0.10)
        assert q_high > q_low

    def test_price_elasticity_is_negative(self):
        bond = make_bond()
        res = PriceElasticityEngine().calculate_elasticity(bond, date(2024, 4, 10), 0.075)
        assert res.price_elasticity < 0

    def test_demand_forecast_generated(self):
        bond = make_bond()
        res = PriceElasticityEngine().calculate_elasticity(bond, date(2024, 4, 10), 0.075)
        assert len(res.demand_forecast) == 11  # 11 price points from -5% to +5%

    def test_optimal_spread_computed(self):
        bond = make_bond()
        res = PriceElasticityEngine().calculate_elasticity(bond, date(2024, 4, 10), 0.075)
        assert -200 <= res.optimal_issuance_spread <= 200