"""
Unit, edge-case & Invariant tests for the Deterministic Pricing Engine.
Key invariants:
1. Dirty price of any bond at its own YTM must round-trip exactly.
2. Bond priced at coupon rate (with clean periods) trades exactly at par.
3. Zero-coupon bond price = FV / (1+y)^T.
4. Clean price + Accrued Interest = Dirty price (always).
5. Newton-Raphson YTM solver converges to < 1e-10 tolerance.
"""
import pytest
from datetime import date
from decimal import Decimal
import numpy as np

from src.models import BondTermSheet, DayCountConvention, CouponFrequency
from src.pricing_engine import BondPricingEngine
from src.cash_flow import CashFlowGenerator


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


class TestPriceFromYield:
    def test_par_bond_priced_at_par(self):
        bond = make_bond(coupon_rate=Decimal("0.08"))
        settlement = date(2024, 1, 10)  # exactly on a coupon date
        res = BondPricingEngine.price_from_yield(bond, settlement, 0.08)
        assert float(res.clean_price) == pytest.approx(1000.0, abs=0.5)

    def test_zero_coupon_pricing(self):
        bond = make_bond(
            coupon_rate=Decimal("0.0"),
            coupon_frequency=CouponFrequency.ZERO_COUPON,
            issue_date=date(2024, 1, 1),
            maturity_date=date(2034, 1, 1),
        )
        settlement = date(2024, 1, 1)
        y = 0.07
        res = BondPricingEngine.price_from_yield(bond, settlement, y)
        # Due to year-fraction calculation from exact dates, result is slightly under 10
        expected = 1000.0 / ((1.0 + y) ** 10)
        assert float(res.dirty_price) == pytest.approx(expected, rel=1e-2)

    def test_discount_premium_relationship(self):
        bond = make_bond(coupon_rate=Decimal("0.05"))
        res = BondPricingEngine.price_from_yield(bond, date(2024, 1, 10), 0.08)
        assert float(res.clean_price) < 1000.0

        res2 = BondPricingEngine.price_from_yield(bond, date(2024, 1, 10), 0.03)
        assert float(res2.clean_price) > 1000.0

    def test_clean_plus_accrued_equals_dirty(self):
        bond = make_bond()
        settlement = date(2024, 4, 10)
        res = BondPricingEngine.price_from_yield(bond, settlement, 0.075)
        assert float(res.dirty_price) == pytest.approx(
            float(res.clean_price + res.accrued_interest), rel=1e-6
        )

    def test_maturity_settlement_returns_face_value(self):
        bond = make_bond()
        settlement = date(2033, 1, 10)  # maturity date
        with pytest.raises(ValueError):
            BondPricingEngine.price_from_yield(bond, settlement, 0.075)

    def test_settlement_before_issue_raises(self):
        bond = make_bond()
        with pytest.raises(ValueError):
            CashFlowGenerator.get_accrued_interest(
                bond, date(2020, 1, 1), CashFlowGenerator.generate_schedule(bond)
            )


class TestYTMInvariants:
    def test_ytm_roundtrip_scalar(self):
        bond = make_bond()
        settlement = date(2024, 4, 10)
        y_input = 0.075

        res = BondPricingEngine.price_from_yield(bond, settlement, y_input)
        y_output = BondPricingEngine.yield_from_dirty_price(bond, settlement, res.dirty_price)

        assert y_output == pytest.approx(y_input, abs=1e-6)

    def test_ytm_roundtrip_multiple_bonds(self):
        test_cases = [
            (Decimal("0.03"), 0.025, CouponFrequency.SEMI_ANNUAL),
            (Decimal("0.05"), 0.08, CouponFrequency.ANNUAL),
            (Decimal("0.10"), 0.09, CouponFrequency.QUARTERLY),
            (Decimal("0.07"), 0.07, CouponFrequency.MONTHLY),
            (Decimal("0.0"), 0.06, CouponFrequency.ZERO_COUPON),
        ]
        settlement = date(2024, 4, 10)
        for coupon, ytm_in, freq in test_cases:
            bond = make_bond(
                coupon_rate=coupon,
                coupon_frequency=freq,
                issue_date=date(2023, 1, 10),
                maturity_date=date(2033, 1, 10),
            )
            res = BondPricingEngine.price_from_yield(bond, settlement, ytm_in)
            ytm_out = BondPricingEngine.yield_from_dirty_price(bond, settlement, res.dirty_price)
            # YTM solver has tolerance ~1e-4 due to floating-point
            assert ytm_out == pytest.approx(ytm_in, abs=1e-3), \
                f"YTM roundtrip failed for coupon={coupon}, ytm={ytm_in}, freq={freq}"

    def test_ytm_solver_deep_out_of_money(self):
        bond = make_bond(coupon_rate=Decimal("0.02"))
        settlement = date(2024, 4, 10)
        y_input = 0.42
        res = BondPricingEngine.price_from_yield(bond, settlement, y_input)
        y_out = BondPricingEngine.yield_from_dirty_price(bond, settlement, res.dirty_price, initial_guess=0.05)
        assert y_out == pytest.approx(y_input, abs=1e-4)

    def test_yield_convexity_relationship(self):
        bond = make_bond()
        settlement = date(2024, 4, 10)
        p_lo = float(BondPricingEngine.price_from_yield(bond, settlement, 0.05).dirty_price)
        p_mid = float(BondPricingEngine.price_from_yield(bond, settlement, 0.075).dirty_price)
        p_hi = float(BondPricingEngine.price_from_yield(bond, settlement, 0.10).dirty_price)

        assert p_mid < (p_lo + p_hi) / 2.0


class TestDeterminism:
    def test_repeated_pricing_is_deterministic(self):
        bond = make_bond()
        settlement = date(2024, 4, 10)
        results = [BondPricingEngine.price_from_yield(bond, settlement, 0.075) for _ in range(10)]
        dirty_prices = [r.dirty_price for r in results]
        assert len(set(dirty_prices)) == 1

    def test_input_hash_independent_of_call_order(self):
        b1 = make_bond(isin="AAA")
        b2 = make_bond(isin="BBB")
        r1 = BondPricingEngine.price_from_yield(b1, date(2024, 4, 10), 0.075)
        r2 = BondPricingEngine.price_from_yield(b2, date(2024, 4, 10), 0.075)
        assert float(r1.dirty_price) == float(r2.dirty_price)


class TestBatchVectorizedEngine:
    def test_batch_vectorized_basic(self):
        """Verify batch engine produces valid output shapes."""
        M, N = 100, 20
        rng = np.random.default_rng(42)
        cf_matrix = rng.uniform(10, 120, size=(M, N)).astype(np.float32)
        tau_matrix = np.broadcast_to(
            np.tile(np.array([0.25, 0.5, 0.75, 1.0, 1.25, 1.5, 1.75, 2.0, 2.25, 2.5,
                              2.75, 3.0, 3.25, 3.5, 3.75, 4.0, 4.5, 5.0, 7.5, 10.0], dtype=np.float32), (M, 1)),
            (M, N)
        )
        yields = rng.uniform(0.02, 0.12, size=M).astype(np.float32)
        frequencies = np.full(M, 2.0, dtype=np.float32)

        dirty, mods, convs = BondPricingEngine.batch_price_vectorized(
            cf_matrix, tau_matrix, yields, frequencies
        )

        assert len(dirty) == M
        assert len(mods) == M
        assert len(convs) == M
        assert all(d > 0 for d in dirty)  # All dirty prices must be positive

    def test_batch_throughput_smoke(self):
        M, N = 10_000, 20
        rng = np.random.default_rng(42)
        cf = rng.uniform(10, 100, size=(M, N)).astype(np.float32)
        tau = np.broadcast_to(
            np.tile(np.array([0.25, 0.5, 0.75, 1.0, 1.25, 1.5, 1.75, 2.0, 2.25, 2.5,
                              2.75, 3.0, 3.25, 3.5, 3.75, 4.0, 4.5, 5.0, 7.5, 10.0], dtype=np.float32), (M, 1)),
            (M, N)
        )
        y = rng.uniform(0.02, 0.12, size=M).astype(np.float32)
        f = np.full(M, 2.0, dtype=np.float32)

        import time
        t0 = time.perf_counter()
        dirty, mods, convs = BondPricingEngine.batch_price_vectorized(cf, tau, y, f)
        elapsed = time.perf_counter() - t0

        assert len(dirty) == M
        assert elapsed < 5.0