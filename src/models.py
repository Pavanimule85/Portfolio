from datetime import date
from decimal import Decimal
from enum import Enum
from typing import List, Optional
from pydantic import BaseModel, Field, field_validator


class DayCountConvention(str, Enum):
    THIRTY_360_US = "30/360_US"
    THIRTY_360_EUROPEAN = "30E/360"
    ACTUAL_ACTUAL_ICMA = "ACTUAL/ACTUAL_ICMA"
    ACTUAL_360 = "ACTUAL/360"
    ACTUAL_365 = "ACTUAL/365"


class CouponFrequency(int, Enum):
    ZERO_COUPON = 0
    ANNUAL = 1
    SEMI_ANNUAL = 2
    QUARTERLY = 4
    MONTHLY = 12


class CashFlow(BaseModel):
    flow_number: int
    date: date
    coupon_amount: Decimal
    principal_amount: Decimal
    total_amount: Decimal
    year_fraction: Decimal

    class Config:
        arbitrary_types_allowed = True


class BondTermSheet(BaseModel):
    isin: str = Field(..., description="12-character International Securities Identification Number")
    name: str = Field(..., description="Issuer/Bond description")
    issue_date: date = Field(..., description="Original bond issuance date")
    maturity_date: date = Field(..., description="Bond redemption/maturity date")
    coupon_rate: Decimal = Field(..., ge=0, description="Annual coupon rate as decimal (e.g., 0.0825 for 8.25%)")
    face_value: Decimal = Field(default=Decimal("1000.00"), gt=0, description="Face / Par value per bond")
    coupon_frequency: CouponFrequency = Field(default=CouponFrequency.SEMI_ANNUAL, description="Coupons per year")
    day_count: DayCountConvention = Field(default=DayCountConvention.ACTUAL_ACTUAL_ICMA, description="Day-count fraction convention")
    redemption_value: Optional[Decimal] = Field(default=None, description="Redemption value at maturity (defaults to face value)")

    @field_validator("maturity_date")
    @classmethod
    def validate_maturity(cls, v: date, info) -> date:
        if "issue_date" in info.data and v <= info.data["issue_date"]:
            raise ValueError("Maturity date must strictly succeed issue date.")
        return v

    def get_redemption_value(self) -> Decimal:
        return self.redemption_value if self.redemption_value is not None else self.face_value


class PricingResult(BaseModel):
    isin: str
    settlement_date: date
    dirty_price: Decimal
    clean_price: Decimal
    accrued_interest: Decimal
    yield_to_maturity: float
    macaulay_duration: float
    modified_duration: float
    convexity: float
    dv01: Decimal
    num_cash_flows: int
    computation_time_micros: float


class BatchPricingSummary(BaseModel):
    total_bonds_priced: int
    total_time_ms: float
    average_latency_micros: float
    throughput_bonds_per_sec: float
    max_price_deviation: float


class ElasticityResult(BaseModel):
    isin: str
    base_price: Decimal
    price_elasticity: float
    yield_elasticity: float
    optimal_issuance_spread: float
    demand_forecast: dict
