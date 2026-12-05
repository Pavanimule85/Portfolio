import calendar
from datetime import date
from decimal import Decimal
from typing import Optional
from src.models import DayCountConvention, CouponFrequency


class DayCountCalculator:
    """
    High-Precision Day-Count Fraction Engine
    Implements standard debt market conventions:
    - 30/360 US (ISDA Bond Basis)
    - 30E/360 (European/ISMA 30/360)
    - ACTUAL/ACTUAL ICMA (Rule 251 for sovereign/corporate bonds)
    - ACTUAL/360 (Money market basis)
    - ACTUAL/365 (English money market basis)
    """

    @staticmethod
    def is_leap_year(year: int) -> bool:
        return calendar.isleap(year)

    @classmethod
    def year_fraction_decimal(
        cls,
        d1: date,
        d2: date,
        convention: DayCountConvention,
        frequency: CouponFrequency = CouponFrequency.SEMI_ANNUAL,
        ref_start: Optional[date] = None,
        ref_end: Optional[date] = None,
    ) -> Decimal:
        """Calculate year fraction with exact 28-digit Decimal precision."""
        if d1 > d2:
            raise ValueError(f"Start date {d1} cannot be after end date {d2}")
        if d1 == d2:
            return Decimal("0.0")

        if convention == DayCountConvention.THIRTY_360_US:
            return cls._thirty_360_us(d1, d2)
        elif convention == DayCountConvention.THIRTY_360_EUROPEAN:
            return cls._thirty_360_european(d1, d2)
        elif convention == DayCountConvention.ACTUAL_ACTUAL_ICMA:
            return cls._actual_actual_icma(d1, d2, frequency, ref_start, ref_end)
        elif convention == DayCountConvention.ACTUAL_360:
            actual_days = Decimal((d2 - d1).days)
            return actual_days / Decimal("360")
        elif convention == DayCountConvention.ACTUAL_365:
            actual_days = Decimal((d2 - d1).days)
            return actual_days / Decimal("365")
        else:
            raise ValueError(f"Unsupported day count convention: {convention}")

    @classmethod
    def year_fraction_float(
        cls,
        d1: date,
        d2: date,
        convention: DayCountConvention,
        frequency: CouponFrequency = CouponFrequency.SEMI_ANNUAL,
        ref_start: Optional[date] = None,
        ref_end: Optional[date] = None,
    ) -> float:
        """High-speed vectorized/scalar float path for throughput optimization."""
        return float(cls.year_fraction_decimal(d1, d2, convention, frequency, ref_start, ref_end))

    @staticmethod
    def _thirty_360_us(d1: date, d2: date) -> Decimal:
        y1, m1, day1 = d1.year, d1.month, d1.day
        y2, m2, day2 = d2.year, d2.month, d2.day

        # ISDA 30/360 US rules per 2006 ISDA Definitions
        # Rule 1: If D1 is 31, set D1 = 30
        # Rule 2: If D1 = 30 (after Rule 1) and D2 = 31, set D2 = 30
        # Rule 3: If D1 is end of Feb and not 30, set D1 = 30
        # Rule 4: If D2 is end of Feb and D1 was modified by Rule 3, set D2 = 30

        d1_last_feb = (m1 == 2 and day1 == calendar.monthrange(y1, 2)[1])
        d2_last_feb = (m2 == 2 and day2 == calendar.monthrange(y2, 2)[1])

        # Apply end-of-February adjustment first
        if d1_last_feb:
            d1_adj = 30
            if d2_last_feb:
                d2_adj = 30
            else:
                d2_adj = min(day2, 30)
        else:
            d1_adj = min(day1, 30)
            if d1_adj == 30:
                d2_adj = min(day2, 30)
            else:
                d2_adj = day2

        numerator = Decimal(360 * (y2 - y1) + 30 * (m2 - m1) + (d2_adj - d1_adj))
        return numerator / Decimal("360")

    @staticmethod
    def _thirty_360_european(d1: date, d2: date) -> Decimal:
        y1, m1, day1 = d1.year, d1.month, d1.day
        y2, m2, day2 = d2.year, d2.month, d2.day

        d1_adj = min(day1, 30)
        d2_adj = min(day2, 30)

        numerator = Decimal(360 * (y2 - y1) + 30 * (m2 - m1) + (d2_adj - d1_adj))
        return numerator / Decimal("360")

    @classmethod
    def _actual_actual_icma(
        cls,
        d1: date,
        d2: date,
        frequency: CouponFrequency,
        ref_start: Optional[date] = None,
        ref_end: Optional[date] = None,
    ) -> Decimal:
        freq_val = int(frequency)
        if freq_val == 0:
            # Zero coupon: Actual days / days in year
            actual_days = Decimal((d2 - d1).days)
            days_in_year = Decimal(366 if cls.is_leap_year(d1.year) else 365)
            return actual_days / days_in_year

        # Regular coupon period calculation
        if ref_start is not None and ref_end is not None:
            coupon_period_days = Decimal((ref_end - ref_start).days)
            actual_days = Decimal((d2 - d1).days)
            return actual_days / (Decimal(freq_val) * coupon_period_days)

        # Fallback multi-year Actual/Actual
        if d1.year == d2.year:
            days_in_year = Decimal(366 if cls.is_leap_year(d1.year) else 365)
            return Decimal((d2 - d1).days) / days_in_year

        total = Decimal("0.0")
        for y in range(d1.year, d2.year + 1):
            y_start = max(d1, date(y, 1, 1))
            y_end = min(d2, date(y, 12, 31))
            if y_start <= y_end:
                days_in_y = Decimal(366 if cls.is_leap_year(y) else 365)
                days_part = Decimal((y_end - y_start).days + (1 if y < d2.year or d2 == date(y, 12, 31) else 0))
                total += days_part / days_in_y
        return total
