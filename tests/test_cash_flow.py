"""
Unit & Invariant tests for Cash-Flow Schedule Generation and Accrued Interest.
"""
import pytest
from datetime import date
from decimal import Decimal

from src.models import BondTermSheet, DayCountConvention, CouponFrequency
from src.cash_flow import CashFlowGenerator, CashFlow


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


class TestScheduleGeneration:
    def test_semi_annual_coupon_count(self):
        # 10-year semi-annual bond should have 20 cash flows
        bond = make_bond()
        schedule = CashFlowGenerator.generate_schedule(bond)
        assert len(schedule) == 20

    def test_annual_coupon_count(self):
        bond = make_bond(coupon_frequency=CouponFrequency.ANNUAL)
        schedule = CashFlowGenerator.generate_schedule(bond)
        assert len(schedule) == 10

    def test_quarterly_coupon_count(self):
        bond = make_bond(coupon_frequency=CouponFrequency.QUARTERLY)
        schedule = CashFlowGenerator.generate_schedule(bond)
        assert len(schedule) == 40

    def test_zero_coupon_single_flow(self):
        bond = make_bond(coupon_rate=Decimal("0.0"), coupon_frequency=CouponFrequency.ZERO_COUPON)
        schedule = CashFlowGenerator.generate_schedule(bond)
        assert len(schedule) == 1
        assert schedule[0].date == bond.maturity_date
        assert schedule[0].coupon_amount == Decimal("0.0")
        assert schedule[0].principal_amount == Decimal("1000.00")

    def test_maturity_date_included(self):
        bond = make_bond()
        schedule = CashFlowGenerator.generate_schedule(bond)
        assert schedule[-1].date == date(2033, 1, 10)

    def test_bullet_redemption_at_maturity(self):
        bond = make_bond()
        schedule = CashFlowGenerator.generate_schedule(bond)
        final_flow = schedule[-1]
        assert final_flow.principal_amount == Decimal("1000.00")
        # All other flows have zero principal
        for cf in schedule[:-1]:
            assert cf.principal_amount == Decimal("0.0")

    def test_total_equals_coupon_plus_principal(self):
        bond = make_bond()
        schedule = CashFlowGenerator.generate_schedule(bond)
        for cf in schedule:
            assert cf.total_amount == cf.coupon_amount + cf.principal_amount

    def test_flow_numbers_sequential(self):
        bond = make_bond()
        schedule = CashFlowGenerator.generate_schedule(bond)
        nums = [cf.flow_number for cf in schedule]
        assert nums == list(range(1, len(schedule) + 1))

    def test_schedule_sorted_ascending(self):
        bond = make_bond()
        schedule = CashFlowGenerator.generate_schedule(bond)
        dates = [cf.date for cf in schedule]
        assert dates == sorted(dates)

    def test_feb_29_maturity_rolls_correctly(self):
        # Maturity on Feb 28 after issue on Feb 29 2020
        bond = make_bond(
            issue_date=date(2020, 2, 29),
            maturity_date=date(2030, 2, 28),
            coupon_frequency=CouponFrequency.ANNUAL,
        )
        schedule = CashFlowGenerator.generate_schedule(bond)
        # Last flow is maturity Feb 28
        assert schedule[-1].date == date(2030, 2, 28)
        # First coupon date is Feb 28, 2021
        assert schedule[0].date == date(2021, 2, 28)
        assert len(schedule) == 10

    def test_redemption_value_override(self):
        bond = make_bond(redemption_value=Decimal("1050.00"))
        schedule = CashFlowGenerator.generate_schedule(bond)
        assert schedule[-1].principal_amount == Decimal("1050.00")


class TestAccruedInterest:
    def test_settlement_on_coupon_date_zero_accrued(self):
        bond = make_bond()
        schedule = CashFlowGenerator.generate_schedule(bond)
        settlement = date(2024, 7, 10)
        ai, last, next_d = CashFlowGenerator.get_accrued_interest(bond, settlement, schedule)
        assert ai == Decimal("0.0")

    def test_settlement_mid_period(self):
        bond = make_bond()
        schedule = CashFlowGenerator.generate_schedule(bond)
        # Settlement 91 days after Jan 10, 2024 coupon date (period Jan 10 to Jul 10 = 182 days)
        settlement = date(2024, 4, 10)
        ai, last, next_d = CashFlowGenerator.get_accrued_interest(bond, settlement, schedule)
        expected = Decimal("1000") * Decimal("0.0825") * Decimal(91) / (Decimal(2) * Decimal(182))
        assert float(ai) == pytest.approx(float(expected), abs=1e-4)

    def test_settlement_on_issue_date(self):
        bond = make_bond()
        schedule = CashFlowGenerator.generate_schedule(bond)
        ai, last, next_d = CashFlowGenerator.get_accrued_interest(bond, bond.issue_date, schedule)
        assert ai == Decimal("0.0")

    def test_settlement_at_maturity(self):
        bond = make_bond()
        schedule = CashFlowGenerator.generate_schedule(bond)
        ai, last, next_d = CashFlowGenerator.get_accrued_interest(bond, bond.maturity_date, schedule)
        assert ai == Decimal("0.0")

    def test_settlement_before_issue_raises(self):
        bond = make_bond()
        schedule = CashFlowGenerator.generate_schedule(bond)
        with pytest.raises(ValueError):
            CashFlowGenerator.get_accrued_interest(bond, date(2020, 1, 1), schedule)

    def test_accrued_invariant_bounded(self):
        # Accrued interest must be strictly less than a full coupon payment
        bond = make_bond()
        schedule = CashFlowGenerator.generate_schedule(bond)
        full_coupon = bond.face_value * bond.coupon_rate / 2
        for day_offset in range(1, 181):
            test_date = date(2024, 1, 10) + __import__("datetime").timedelta(days=day_offset)
            ai, _, _ = CashFlowGenerator.get_accrued_interest(bond, test_date, schedule)
            assert 0 <= ai < full_coupon
