from datetime import date
from decimal import Decimal
from typing import List, Optional
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel

from src.models import (
    BondTermSheet,
    PricingResult,
    DayCountConvention,
    CouponFrequency,
    ElasticityResult,
)
from src.pricing_engine import BondPricingEngine
from src.risk_sensitivities import RiskSensitivitiesEngine
from src.elasticity import PriceElasticityEngine

app = FastAPI(
    title="Yubi High-Precision Bond Pricing Engine API",
    version="1.0.0",
    description="Deterministic high-throughput fixed-income pricing and risk engine",
)


class PriceFromYieldRequest(BaseModel):
    bond: BondTermSheet
    settlement_date: date
    yield_to_maturity: float


class YieldFromPriceRequest(BaseModel):
    bond: BondTermSheet
    settlement_date: date
    dirty_price: Decimal
    initial_guess: Optional[float] = 0.08


class RiskSensitivitiesRequest(BaseModel):
    bond: BondTermSheet
    settlement_date: date
    yield_to_maturity: float
    scenarios_bp: Optional[List[int]] = [-100, -50, -25, 25, 50, 100]


class ElasticityRequest(BaseModel):
    bond: BondTermSheet
    settlement_date: date
    yield_to_maturity: float


@app.get("/health")
def health_check():
    return {"status": "healthy", "service": "yubi-bond-pricing-engine", "version": "1.0.0"}


@app.post("/price", response_model=PricingResult)
def calculate_price(req: PriceFromYieldRequest):
    try:
        return BondPricingEngine.price_from_yield(req.bond, req.settlement_date, req.yield_to_maturity)
    except Exception as e:
        raise HTTPException(status_code=400, detail=str(e))


@app.post("/yield")
def calculate_yield(req: YieldFromPriceRequest):
    try:
        ytm = BondPricingEngine.yield_from_dirty_price(
            req.bond, req.settlement_date, req.dirty_price, req.initial_guess
        )
        return {"isin": req.bond.isin, "calculated_ytm": ytm, "settlement_date": req.settlement_date}
    except Exception as e:
        raise HTTPException(status_code=400, detail=str(e))


@app.post("/sensitivities")
def calculate_sensitivities(req: RiskSensitivitiesRequest):
    try:
        scenarios = RiskSensitivitiesEngine.evaluate_yield_scenarios(
            req.bond, req.settlement_date, req.yield_to_maturity, req.scenarios_bp
        )
        krds = RiskSensitivitiesEngine.compute_key_rate_durations(
            req.bond, req.settlement_date, req.yield_to_maturity
        )
        return {"isin": req.bond.isin, "scenarios": scenarios, "key_rate_durations": krds}
    except Exception as e:
        raise HTTPException(status_code=400, detail=str(e))


@app.post("/elasticity", response_model=ElasticityResult)
def calculate_elasticity(req: ElasticityRequest):
    try:
        engine = PriceElasticityEngine()
        return engine.calculate_elasticity(req.bond, req.settlement_date, req.yield_to_maturity)
    except Exception as e:
        raise HTTPException(status_code=400, detail=str(e))
