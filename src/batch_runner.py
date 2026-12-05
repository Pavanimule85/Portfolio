"""
Yubi Bond Pricing Engine - Main Execution Pipeline
One-command end-to-end demonstration & benchmark.
"""
import json
import time
from datetime import date
from decimal import Decimal
from typing import List
import numpy as np

from src.models import BondTermSheet, DayCountConvention, CouponFrequency
from src.pricing_engine import BondPricingEngine
from src.risk_sensitivities import RiskSensitivitiesEngine
from src.elasticity import PriceElasticityEngine
from src.cash_flow import CashFlowGenerator


def build_sample_bonds() -> List[BondTermSheet]:
    return [
        BondTermSheet(
            isin="INE002A07J16",
            name="State Bank of India 8.25% 2033",
            issue_date=date(2023, 1, 10),
            maturity_date=date(2033, 1, 10),
            coupon_rate=Decimal("0.0825"),
            face_value=Decimal("1000.00"),
            coupon_frequency=CouponFrequency.SEMI_ANNUAL,
            day_count=DayCountConvention.ACTUAL_ACTUAL_ICMA,
        ),
        BondTermSheet(
            isin="INE469I08182",
            name="NABARD Rural Bond 7.50% 2028",
            issue_date=date(2021, 4, 1),
            maturity_date=date(2028, 4, 1),
            coupon_rate=Decimal("0.075"),
            face_value=Decimal("1000.00"),
            coupon_frequency=CouponFrequency.ANNUAL,
            day_count=DayCountConvention.ACTUAL_365,
        ),
        BondTermSheet(
            isin="INE758I08",
            name="Tata Capital Zero Coupon 2027",
            issue_date=date(2024, 7, 1),
            maturity_date=date(2027, 7, 1),
            coupon_rate=Decimal("0.0"),
            face_value=Decimal("1000.00"),
            coupon_frequency=CouponFrequency.ZERO_COUPON,
            day_count=DayCountConvention.ACTUAL_ACTUAL_ICMA,
        ),
        BondTermSheet(
            isin="US912810TW56",
            name="US Treasury Benchmark 30Y",
            issue_date=date(1998, 11, 16),
            maturity_date=date(2028, 11, 15),
            coupon_rate=Decimal("0.06125"),
            face_value=Decimal("1000.00"),
            coupon_frequency=CouponFrequency.SEMI_ANNUAL,
            day_count=DayCountConvention.THIRTY_360_US,
        ),
    ]


def run_benchmark():
    print("=" * 80)
    print("YUBI HIGH-PRECISION BOND PRICING ENGINE - MAIN PIPELINE")
    print("=" * 80)

    bonds = build_sample_bonds()
    settlement = date(2025, 6, 30)
    base_yield = 0.075

    # Section 1: Individual Pricing & Risk Analytics
    print("\n[1] INDIVIDUAL BOND PRICING & RISK METRICS")
    print("-" * 80)
    pricing_results = []
    for bond in bonds:
        res = BondPricingEngine.price_from_yield(bond, settlement, base_yield)
        pricing_results.append(res)
        print(f"\nISIN: {res.isin}")
        print(f"  Settlement Date     : {res.settlement_date}")
        print(f"  Dirty Price         : {res.dirty_price}")
        print(f"  Accrued Interest    : {res.accrued_interest}")
        print(f"  Clean Price         : {res.clean_price}")
        print(f"  YTM                 : {res.yield_to_maturity:.6%}")
        print(f"  Macaulay Duration   : {res.macaulay_duration:.6f} yrs")
        print(f"  Modified Duration   : {res.modified_duration:.6f}")
        print(f"  Convexity           : {res.convexity:.6f}")
        print(f"  DV01 (per bond)     : {res.dv01}")
        print(f"  Number of Cashflows : {res.num_cash_flows}")
        print(f"  Latency             : {res.computation_time_micros:.2f} microsec")

    # Section 2: Yield Curve Scenario & Key-Rate Durations
    print("\n[2] YIELD CURVE STRESS SCENARIOS & KEY-RATE DURATIONS")
    print("-" * 80)
    for bond in bonds[:2]:
        scenarios = RiskSensitivitiesEngine.evaluate_yield_scenarios(bond, settlement, base_yield)
        print(f"\nBond: {bond.isin}")
        for key, val in scenarios.items():
            print(f"  {key:>8}: Exact dP = {val['exact_pct_change']:+.6%} | "
                  f"Taylor Approx = {val['taylor_approx_pct']:+.6%} | "
                  f"Error = {val['taylor_error_bps']:.4f} bps")

        krds = RiskSensitivitiesEngine.compute_key_rate_durations(bond, settlement, base_yield)
        print(f"  Key-Rate Durations: " + ", ".join(f"{t}y: {d:.4f}" for t, d in krds.items()))

    # Section 3: Price Elasticity of Demand & Issuance Optimization
    print("\n[3] PRICE ELASTICITY OF DEMAND & ISSUANCE SPREAD OPTIMIZATION")
    print("-" * 80)
    elasticity_engine = PriceElasticityEngine()
    for bond in bonds[:2]:
        res = elasticity_engine.calculate_elasticity(bond, settlement, base_yield)
        print(f"\nBond: {bond.isin}")
        print(f"  Base Clean Price        : {res.base_price}")
        print(f"  Price Elasticity (Ed)   : {res.price_elasticity:.6f}")
        print(f"  Yield Elasticity (Ey)   : {res.yield_elasticity:.6f}")
        print(f"  Optimal Spread (bps)    : {res.optimal_issuance_spread:.4f}")
        print(f"  Demand Curve (samples)  : " + ", ".join(f"P{p}: {q:.1f} Cr" for p, q in list(res.demand_forecast.items())[:5]))

    # Section 4: High-Throughput Vectorized Benchmark
    print("\n[4] HIGH-THROUGHPUT VECTORIZED BATCH BENCHMARK")
    print("-" * 80)
    M, N = 100_000, 20  # 100k bonds for practical memory usage
    rng = np.random.default_rng(42)
    cf_matrix = rng.uniform(10, 120, size=(M, N)).astype(np.float32)
    tau_matrix = np.broadcast_to(
        np.tile(np.array([0.25, 0.5, 0.75, 1.0, 1.25, 1.5, 1.75, 2.0, 2.25, 2.5,
                          2.75, 3.0, 3.25, 3.5, 3.75, 4.0, 4.5, 5.0, 7.5, 10.0], dtype=np.float32), (M, 1)),
        (M, N)
    )
    yields = rng.uniform(0.02, 0.12, size=M).astype(np.float32)
    frequencies = np.full(M, 2.0, dtype=np.float32)

    t_start = time.perf_counter()
    dirty, mods, convs = BondPricingEngine.batch_price_vectorized(
        cf_matrix, tau_matrix, yields, frequencies
    )
    t_elapsed = time.perf_counter() - t_start
    throughput = M / t_elapsed

    print(f"  Bonds Priced (Simultaneous) : {M:,}")
    print(f"  Cashflows per Bond          : {N}")
    print(f"  Total Elapsed Time          : {t_elapsed * 1000:.2f} ms")
    print(f"  Throughput                  : {throughput:,.0f} bonds/sec")
    print(f"  Sample Dirty Prices         : {dirty[:5]}")
    print(f"  Sample Modified Durations   : {mods[:5]}")

    print("\n" + "=" * 80)
    print("PIPELINE COMPLETE")
    print("=" * 80)


if __name__ == "__main__":
    run_benchmark()