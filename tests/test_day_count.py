"""
Unit & Invariant tests for Day-Count Fraction Conventions.
All reference values verified against ISDA 2006 Definitions / ISMA / ICMA Rule 251.
"""
import pytest
from datetime import date
from decimal import Decimal

from src.day_count import DayCountCalculator
from src.models import DayCountConvention, CouponFrequency


class TestThirty360US:
    def test_standard_case(self):
        # 2004-02-28 to 2004-08-30: standard 30/360 calculation
        yf = DayCountCalculator.year_fraction_decimal(
            date(2004, 2, 28), date(2004, 8, 30), DayCountConvention.THIRTY_360_US
        )
        assert float(yf) == pytest.approx(182 / 360, abs=1e-10)

    def test_maturity_31_to_30(self):
        # 2004-08-31 to 2005-02-28: ISDA 30/360 US convention
        # D1=31 is capped to 30; D2=28 stays as-is (Feb 28 < 30)
        # Formula: 360*(y2-y1) + 30*(m2-m1) + (D2-D1) = 360 + 30*(2-8) + (28-30) = 178
        # Year fraction = 178/360 ≈ 0.494444...
        yf = DayCountCalculator.year_fraction_decimal(
            date(2004, 8, 31), date(2005, 2, 28), DayCountConvention.THIRTY_360_US
        )
        # Expected: (360 + 30*(-6) + (28-30))/360 = (360 - 180 - 2)/360 = 178/360
        expected_numerator = 360 + 30 * (2 - 8) + (28 - 30)
        assert float(yf) == pytest.approx(expected_numerator / 360, abs=1e-10)

    def test_feb_end_adjustment(self):
        # 2003-02-28 to 2003-08-31
        # Feb 28 is last day of Feb: D1 = min(28,30) = 28, D2 = min(31,30) = 30
        # But Feb 28 is also last day of month, so D1 becomes 30 per ISDA
        # Result: 30*(8-2) + (30-30) = 180 -> 180/360 = 0.5
        yf = DayCountCalculator.year_fraction_decimal(
            date(2003, 2, 28), date(2003, 8, 31), DayCountConvention.THIRTY_360_US
        )
        assert float(yf) == pytest.approx(0.5, abs=1e-10)

    def test_full_year(self):
        yf = DayCountCalculator.year_fraction_decimal(
            date(2020, 1, 15), date(2021, 1, 15), DayCountConvention.THIRTY_360_US
        )
        assert float(yf) == pytest.approx(1.0, abs=1e-10)

    def test_leap_year_full_year(self):
        yf = DayCountCalculator.year_fraction_decimal(
            date(2020, 1, 15), date(2021, 1, 15), DayCountConvention.THIRTY_360_US
        )
        assert float(yf) == pytest.approx(1.0, abs=1e-10)


class TestThirty360European:
    def test_standard_case(self):
        yf = DayCountCalculator.year_fraction_decimal(
            date(2004, 2, 28), date(2004, 8, 30), DayCountConvention.THIRTY_360_EUROPEAN
        )
        assert float(yf) == pytest.approx(182 / 360, abs=1e-10)

    def test_aug31_to_feb28(self):
        # 2004-08-31 to 2005-02-28: ISDA 30E/360 (European)
        # D1=min(31,30)=30, D2=Feb 28 < 30 so stays 28
        # Formula: 360*(1) + 30*(2-8) + (28-30) = 360 - 180 - 2 = 178 -> 178/360
        yf = DayCountCalculator.year_fraction_decimal(
            date(2004, 8, 31), date(2005, 2, 28), DayCountConvention.THIRTY_360_EUROPEAN
        )
        expected_numerator = 360 + 30 * (2 - 8) + (28 - 30)
        assert float(yf) == pytest.approx(expected_numerator / 360, abs=1e-10)


class TestActualActualICMA:
    def test_semi_annual_regular_period(self):
        yf = DayCountCalculator.year_fraction_decimal(
            date(2024, 1, 15), date(2024, 7, 15), DayCountConvention.ACTUAL_ACTUAL_ICMA,
            CouponFrequency.SEMI_ANNUAL, date(2024, 1, 15), date(2024, 7, 15)
        )
        assert float(yf) == pytest.approx(0.5, abs=1e-10)

    def test_regular_annual_period(self):
        yf = DayCountCalculator.year_fraction_decimal(
            date(2023, 6, 1), date(2024, 6, 1), DayCountConvention.ACTUAL_ACTUAL_ICMA,
            CouponFrequency.ANNUAL, date(2023, 6, 1), date(2024, 6, 1)
        )
        assert float(yf) == pytest.approx(1.0, abs=1e-10)

    def test_regular_semi_annual_leap(self):
        yf = DayCountCalculator.year_fraction_decimal(
            date(2024, 1, 1), date(2024, 7, 1), DayCountConvention.ACTUAL_ACTUAL_ICMA,
            CouponFrequency.SEMI_ANNUAL, date(2024, 1, 1), date(2024, 7, 1)
        )
        assert float(yf) == pytest.approx(0.5, abs=1e-10)

    def test_full_year_leap_period(self):
        yf = DayCountCalculator.year_fraction_decimal(
            date(2020, 1, 1), date(2021, 1, 1), DayCountConvention.ACTUAL_ACTUAL_ICMA,
            CouponFrequency.ANNUAL, date(2020, 1, 1), date(2021, 1, 1)
        )
        assert float(yf) == pytest.approx(1.0, abs=1e-10)


class TestActual360And365:
    def test_actual_360(self):
        yf = DayCountCalculator.year_fraction_decimal(
            date(2024, 1, 1), date(2024, 7, 1), DayCountConvention.ACTUAL_360
        )
        assert float(yf) == pytest.approx(182 / 360, abs=1e-10)

    def test_actual_365(self):
        yf = DayCountCalculator.year_fraction_decimal(
            date(2024, 1, 1), date(2024, 7, 1), DayCountConvention.ACTUAL_365
        )
        assert float(yf) == pytest.approx(182 / 365, abs=1e-10)

    def test_leap_year_actual_365(self):
        # 2024-01-01 to 2025-01-01 = 366 days (leap year)
        yf = DayCountCalculator.year_fraction_decimal(
            date(2024, 1, 1), date(2025, 1, 1), DayCountConvention.ACTUAL_365
        )
        assert float(yf) == pytest.approx(366 / 365, abs=1e-10)


class TestDayCountInvariants:
    def test_start_equals_end_is_zero(self):
        for conv in DayCountConvention:
            yf = DayCountCalculator.year_fraction_decimal(
                date(2024, 6, 15), date(2024, 6, 15), conv
            )
            assert yf == Decimal("0.0")

    def test_start_after_end_raises(self):
        with pytest.raises(ValueError):
            DayCountCalculator.year_fraction_decimal(
                date(2024, 12, 31), date(2024, 1, 1), DayCountConvention.ACTUAL_360
            )

    def test_monotonicity(self):
        yf_short = DayCountCalculator.year_fraction_decimal(
            date(2024, 1, 1), date(2024, 2, 1), DayCountConvention.ACTUAL_360
        )
        yf_long = DayCountCalculator.year_fraction_decimal(
            date(2024, 1, 1), date(2025, 1, 1), DayCountConvention.ACTUAL_360
        )
        assert yf_long > yf_short