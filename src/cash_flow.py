from datetime import date
from decimal import Decimal
from typing import List, Tuple
from src.models import BondTermSheet, CashFlow, CouponFrequency
from src.day_count import DayCountCalculator


class CashFlowGenerator:
    """
    Deterministic Cash Flow Schedule Generator.
    Works backwards from maturity date to generate regular coupon cycles,
    handling short/long stub periods at issuance and bullet principal redemption.
    """

    @classmethod
    def generate_schedule(cls, bond: BondTermSheet) -> List[CashFlow]:
        if bond.coupon_frequency == CouponFrequency.ZERO_COUPON:
            # Single cash flow at maturity
            total_amount = bond.get_redemption_value()
            yf = DayCountCalculator.year_fraction_decimal(
                bond.issue_date, bond.maturity_date, bond.day_count, bond.coupon_frequency
            )
            return [
                CashFlow(
                    flow_number=1,
                    date=bond.maturity_date,
                    coupon_amount=Decimal("0.0"),
                    principal_amount=total_amount,
                    total_amount=total_amount,
                    year_fraction=yf,
                )
            ]

        freq = int(bond.coupon_frequency)
        months_step = 12 // freq

        # Roll backward from maturity date
        coupon_dates = [bond.maturity_date]
        curr_y = bond.maturity_date.year
        curr_m = bond.maturity_date.month
        target_day = bond.maturity_date.day

        while True:
            curr_m -= months_step
            while curr_m <= 0:
                curr_m += 12
                curr_y -= 1

            # Adjust for variable month lengths (e.g. Feb 28/29, 30-day months)
            import calendar
            max_day = calendar.monthrange(curr_y, curr_m)[1]
            actual_day = min(target_day, max_day)
            prev_coupon_date = date(curr_y, curr_m, actual_day)

            if prev_coupon_date <= bond.issue_date:
                break
            coupon_dates.append(prev_coupon_date)

        coupon_dates.reverse()

        schedule: List[CashFlow] = []
        prev_date = bond.issue_date

        for i, c_date in enumerate(coupon_dates):
            is_last = (i == len(coupon_dates) - 1)
            # Regular coupon period reference for ICMA
            ref_start = prev_date
            ref_end = c_date

            yf = DayCountCalculator.year_fraction_decimal(
                prev_date, c_date, bond.day_count, bond.coupon_frequency, ref_start, ref_end
            )

            # Coupon amount = Face Value * Annual Coupon Rate * Year Fraction
            c_amount = (bond.face_value * bond.coupon_rate * yf).quantize(Decimal("0.000001"))
            p_amount = bond.get_redemption_value() if is_last else Decimal("0.0")
            total = c_amount + p_amount

            schedule.append(
                CashFlow(
                    flow_number=i + 1,
                    date=c_date,
                    coupon_amount=c_amount,
                    principal_amount=p_amount,
                    total_amount=total,
                    year_fraction=yf,
                )
            )
            prev_date = c_date

        return schedule

    @classmethod
    def get_accrued_interest(
        cls,
        bond: BondTermSheet,
        settlement_date: date,
        schedule: List[CashFlow],
    ) -> Tuple[Decimal, date, date]:
        """
        Calculates accrued interest from the last coupon date to settlement date.
        Returns: (accrued_interest, last_coupon_date, next_coupon_date)
        """
        if settlement_date < bond.issue_date:
            raise ValueError(f"Settlement date {settlement_date} cannot precede issue date {bond.issue_date}")
        if settlement_date >= bond.maturity_date:
            return Decimal("0.0"), bond.maturity_date, bond.maturity_date

        if bond.coupon_frequency == CouponFrequency.ZERO_COUPON:
            return Decimal("0.0"), bond.issue_date, bond.maturity_date

        # Locate the coupon cycle bounding settlement_date
        last_date = bond.issue_date
        next_date = schedule[0].date

        for cf in schedule:
            if cf.date <= settlement_date:
                last_date = cf.date
            else:
                next_date = cf.date
                break

        if settlement_date == last_date:
            return Decimal("0.0"), last_date, next_date

        yf = DayCountCalculator.year_fraction_decimal(
            last_date, settlement_date, bond.day_count, bond.coupon_frequency, last_date, next_date
        )
        accrued = (bond.face_value * bond.coupon_rate * yf).quantize(Decimal("0.000001"))
        return accrued, last_date, next_date
