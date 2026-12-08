"""
Service-Oriented Distribution Network Optimization (MILP)
Project 2/6 - DataCo Supply Chain Dataset

Stages covered:
  Stage 1: Data collection, exploration, sample counts, and late-delivery fractions
  Stage 2: Optimization input tables (demand, facility capacities/fixed costs,
           facility-market-mode unit shipping costs, and empirical late fractions)
  Stage 3: MILP formulation (SciPy HiGHS), optimal solution, and benchmark comparison
           (vs. cheapest-mode allocation and historical mode-mix baseline)
  Stage 4: Scenario & sensitivity analysis (80/85/90/95% service targets + infeasibility
           reporting, feasible service sweep, and capacity disruption scenarios)
  Stage 5: Structured outputs saved to JSON/CSV for reporting and managerial insights

Usage:
  python3 service_network_milp.py [path_to_Order_Level_Data.xlsx]
"""

import json
import os
import sys
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.optimize import milp, LinearConstraint, Bounds


# ---------------------------------------------------------------------------
# Stage 2 Approved Assumptions (Transparent & Configurable)
# ---------------------------------------------------------------------------
FACILITIES = [
    {"facility": "DC_EU",    "location": "Rotterdam, NL",      "home_market": "Europe",       "capacity": 26000, "fixed_cost": 240000.0},
    {"facility": "DC_APAC",  "location": "Singapore, SG",      "home_market": "Pacific Asia", "capacity": 25000, "fixed_cost": 230000.0},
    {"facility": "DC_LATAM", "location": "Sao Paulo, BR",      "home_market": "LATAM",        "capacity": 22000, "fixed_cost": 200000.0},
    {"facility": "DC_USCA",  "location": "Chicago, US",        "home_market": "USCA",         "capacity": 14000, "fixed_cost": 150000.0},
    {"facility": "DC_AF",    "location": "Johannesburg, ZA",   "home_market": "Africa",       "capacity":  8000, "fixed_cost": 110000.0},
]

# Base lane shipping cost ($/order) for Standard Class (1.00x multiplier)
BASE_LANE_COSTS = {
    "DC_EU":    {"Europe": 11.0, "Africa": 24.0, "USCA": 26.0, "Pacific Asia": 34.0, "LATAM": 34.0},
    "DC_APAC":  {"Pacific Asia": 10.0, "Africa": 32.0, "Europe": 34.0, "USCA": 35.0, "LATAM": 38.0},
    "DC_LATAM": {"LATAM": 11.0, "USCA": 22.0, "Europe": 34.0, "Africa": 35.0, "Pacific Asia": 38.0},
    "DC_USCA":  {"USCA": 10.0, "LATAM": 22.0, "Europe": 26.0, "Pacific Asia": 35.0, "Africa": 36.0},
    "DC_AF":    {"Africa": 12.0, "Europe": 24.0, "Pacific Asia": 32.0, "LATAM": 35.0, "USCA": 36.0},
}

MODE_MULTIPLIERS = {
    "Standard Class": 1.00,
    "Second Class":   1.35,
    "First Class":    1.80,
    "Same Day":       2.50,
}

MARKETS = ["Europe", "Pacific Asia", "LATAM", "USCA", "Africa"]
MODES = ["Standard Class", "Second Class", "First Class", "Same Day"]


# ---------------------------------------------------------------------------
# Stage 1: Load & Explore Order-Level Cleaned Data
# ---------------------------------------------------------------------------
def load_and_explore(xlsx_path: str):
    """Read cleaned order-level data and compute Stage 1 summaries."""
    df = pd.read_excel(xlsx_path, sheet_name="Table")

    # Verify late flag consistency
    computed_late = (df["Actual Days"] > df["Scheduled Days"]).astype(int)
    mismatch_count = int((df["Late Flag"] != computed_late).sum())

    # Market demand
    market_demand = (
        df.groupby("Market")
        .agg(
            orders=("Order Id", "count"),
            total_units=("Total Quantity", "sum"),
            late_orders=("Late Flag", "sum"),
            late_fraction=("Late Flag", "mean"),
        )
        .reindex(MARKETS)
        .reset_index()
    )
    market_demand["demand_share"] = market_demand["orders"] / market_demand["orders"].sum()

    # Market x Shipping Mode exploration (sample counts & late fractions)
    mm_summary = (
        df.groupby(["Market", "Shipping Mode"])
        .agg(
            sample_count=("Order Id", "count"),
            total_units=("Total Quantity", "sum"),
            late_orders=("Late Flag", "sum"),
            late_fraction=("Late Flag", "mean"),
            avg_actual_days=("Actual Days", "mean"),
            avg_scheduled_days=("Scheduled Days", "mean"),
        )
        .reset_index()
    )
    mm_summary["on_time_fraction"] = 1.0 - mm_summary["late_fraction"]

    # Mode overall summary
    mode_summary = (
        df.groupby("Shipping Mode")
        .agg(
            orders=("Order Id", "count"),
            late_orders=("Late Flag", "sum"),
            late_fraction=("Late Flag", "mean"),
            avg_actual_days=("Actual Days", "mean"),
            avg_scheduled_days=("Scheduled Days", "mean"),
        )
        .reindex(MODES)
        .reset_index()
    )
    mode_summary["order_share"] = mode_summary["orders"] / mode_summary["orders"].sum()
    mode_summary["on_time_fraction"] = 1.0 - mode_summary["late_fraction"]

    # Regional sparsity check (for Stage 1 documentation)
    reg_counts = (
        df.groupby(["Order Region", "Shipping Mode"])["Order Id"]
        .count()
        .reset_index(name="sample_count")
    )
    sparse_region_groups = int((reg_counts["sample_count"] < 30).sum())

    return {
        "df": df,
        "mismatch_count": mismatch_count,
        "market_demand": market_demand,
        "mm_summary": mm_summary,
        "mode_summary": mode_summary,
        "sparse_region_groups": sparse_region_groups,
    }


# ---------------------------------------------------------------------------
# Stage 2: Build Optimization Input Tables
# ---------------------------------------------------------------------------
def build_inputs(stage1: dict):
    """Construct demand dict, facility DataFrame, late fraction dict, and cost table."""
    demand = dict(zip(stage1["market_demand"]["Market"], stage1["market_demand"]["orders"]))
    facilities_df = pd.DataFrame(FACILITIES)

    # Late fraction p[m, k] (no facility-specific delay effects per Stage 2 rule)
    late_prob = {
        (row["Market"], row["Shipping Mode"]): float(row["late_fraction"])
        for _, row in stage1["mm_summary"].iterrows()
    }

    # Historical mode shares per market (for historical benchmark comparison)
    hist_share = {}
    for m in MARKETS:
        sub = stage1["mm_summary"][stage1["mm_summary"]["Market"] == m]
        tot = sub["sample_count"].sum()
        for _, row in sub.iterrows():
            hist_share[(m, row["Shipping Mode"])] = float(row["sample_count"] / tot)

    # Facility x Market x Mode unit shipping cost
    cost_rows = []
    unit_cost = {}
    for f_info in FACILITIES:
        f = f_info["facility"]
        for m in MARKETS:
            base = BASE_LANE_COSTS[f][m]
            for k in MODES:
                c = round(base * MODE_MULTIPLIERS[k], 2)
                unit_cost[(f, m, k)] = c
                cost_rows.append({
                    "facility": f,
                    "market": m,
                    "shipping_mode": k,
                    "base_lane_cost": base,
                    "mode_multiplier": MODE_MULTIPLIERS[k],
                    "unit_shipping_cost": c,
                    "late_fraction": late_prob[(m, k)],
                })
    cost_df = pd.DataFrame(cost_rows)

    return {
        "demand": demand,
        "total_demand": sum(demand.values()),
        "facilities_df": facilities_df,
        "late_prob": late_prob,
        "hist_share": hist_share,
        "unit_cost": unit_cost,
        "cost_df": cost_df,
    }


# ---------------------------------------------------------------------------
# Stage 3: MILP Solver (SciPy HiGHS)
# ---------------------------------------------------------------------------
def solve_distribution_milp(
    inputs: dict,
    service_target: float = 0.0,
    capacity_overrides: dict = None,
    allowed_modes: list = None,
    enforce_hist_mode_mix: bool = False,
    scenario_name: str = "Baseline",
):
    """
    Formulate and solve the Service-Oriented Distribution Network MILP.

    Variables:
      y_f in {0, 1}          : open facility f (index 0 .. n_f-1)
      x_{f,m,k} >= 0         : shipments from facility f to market m via mode k

    Objective:
      min sum_f FC_f * y_f + sum_{f,m,k} c_{f,m,k} * x_{f,m,k}

    Constraints:
      1. Demand:   sum_{f,k} x_{f,m,k} == D_m                          for all m
      2. Capacity: sum_{m,k} x_{f,m,k} - Cap_f * y_f <= 0              for all f
      3. Service:  sum_{f,m,k} p_{m,k} * x_{f,m,k} <= (1 - S) * D_tot
      4. Optional: enforce historical mode mix per market (for benchmark)
    """
    fac_df = inputs["facilities_df"].copy()
    if capacity_overrides:
        for f_name, new_cap in capacity_overrides.items():
            fac_df.loc[fac_df["facility"] == f_name, "capacity"] = new_cap

    fac_names = list(fac_df["facility"])
    caps = dict(zip(fac_df["facility"], fac_df["capacity"]))
    fcs = dict(zip(fac_df["facility"], fac_df["fixed_cost"]))
    demand = inputs["demand"]
    total_demand = inputs["total_demand"]
    late_prob = inputs["late_prob"]
    unit_cost = inputs["unit_cost"]
    hist_share = inputs["hist_share"]

    active_modes = allowed_modes if allowed_modes is not None else MODES

    n_f = len(fac_names)
    x_keys = [(f, m, k) for f in fac_names for m in MARKETS for k in active_modes]
    n_x = len(x_keys)
    n_vars = n_f + n_x

    # Objective coefficients
    c_vec = np.zeros(n_vars, dtype=float)
    for i, f in enumerate(fac_names):
        c_vec[i] = fcs[f]
    for j, (f, m, k) in enumerate(x_keys):
        c_vec[n_f + j] = unit_cost[(f, m, k)]

    # Integrality: y_f binary (1), x_{f,m,k} continuous (0)
    integrality = np.zeros(n_vars, dtype=int)
    integrality[:n_f] = 1

    # Variable bounds
    lb = np.zeros(n_vars, dtype=float)
    ub = np.full(n_vars, np.inf, dtype=float)
    ub[:n_f] = 1.0
    # Force y_f = 0 if capacity is 0 (disrupted offline facility)
    for i, f in enumerate(fac_names):
        if caps[f] <= 0:
            ub[i] = 0.0

    rows = []
    lhs = []
    rhs = []

    # 1. Demand satisfaction (or exact market-mode demand if enforce_hist_mode_mix)
    if enforce_hist_mode_mix:
        for m in MARKETS:
            for k in active_modes:
                row = np.zeros(n_vars, dtype=float)
                for j, (f, mm, kk) in enumerate(x_keys):
                    if mm == m and kk == k:
                        row[n_f + j] = 1.0
                target_d = demand[m] * hist_share[(m, k)]
                rows.append(row)
                lhs.append(target_d)
                rhs.append(target_d)
    else:
        for m in MARKETS:
            row = np.zeros(n_vars, dtype=float)
            for j, (f, mm, kk) in enumerate(x_keys):
                if mm == m:
                    row[n_f + j] = 1.0
            rows.append(row)
            lhs.append(float(demand[m]))
            rhs.append(float(demand[m]))

    # 2. Facility capacity constraints: sum_{m,k} x_{f,m,k} - Cap_f * y_f <= 0
    for i, f in enumerate(fac_names):
        row = np.zeros(n_vars, dtype=float)
        row[i] = -float(caps[f])
        for j, (ff, mm, kk) in enumerate(x_keys):
            if ff == f:
                row[n_f + j] = 1.0
        rows.append(row)
        lhs.append(-np.inf)
        rhs.append(0.0)

    # 3. Network service-level constraint: expected late <= (1 - service_target) * total_demand
    if service_target > 0.0:
        row = np.zeros(n_vars, dtype=float)
        for j, (f, m, k) in enumerate(x_keys):
            row[n_f + j] = late_prob[(m, k)]
        max_late = (1.0 - service_target) * total_demand
        rows.append(row)
        lhs.append(-np.inf)
        rhs.append(max_late)

    A = np.vstack(rows)
    constraints = LinearConstraint(A, lb=lhs, ub=rhs)
    bounds = Bounds(lb=lb, ub=ub)

    res = milp(c=c_vec, integrality=integrality, bounds=bounds, constraints=constraints)

    # Compute theoretical bounds for infeasibility diagnostics
    avail_cap = float(sum(caps.values()))
    min_possible_late = sum(
        demand[m] * min(late_prob[(m, k)] for k in active_modes) for m in MARKETS
    )
    max_achievable_service = 1.0 - (min_possible_late / total_demand)

    if not res.success:
        reasons = []
        if avail_cap < total_demand:
            reasons.append(
                f"Capacity shortfall: available capacity ({avail_cap:,.0f}) < total demand ({total_demand:,.0f}); deficit = {total_demand - avail_cap:,.0f} orders"
            )
        if service_target > max_achievable_service + 1e-9:
            reasons.append(
                f"Service target ({service_target:.1%}) exceeds empirical maximum achievable on-time rate ({max_achievable_service:.2%})"
            )
        return {
            "scenario": scenario_name,
            "status": "Infeasible",
            "service_target": service_target,
            "available_capacity": avail_cap,
            "total_cost": None,
            "fixed_cost": None,
            "shipping_cost": None,
            "open_facilities": [],
            "num_open": 0,
            "expected_late_orders": None,
            "achieved_late_rate": None,
            "achieved_on_time_rate": None,
            "max_achievable_on_time": max_achievable_service,
            "infeasibility_reason": "; ".join(reasons) if reasons else res.message,
            "allocations": [],
            "facility_usage": [],
            "mode_mix": {},
        }

    sol = res.x
    y_sol = {fac_names[i]: int(round(sol[i])) for i in range(n_f)}
    open_facs = [f for f, v in y_sol.items() if v == 1]

    fixed_cost = sum(fcs[f] * y_sol[f] for f in fac_names)
    shipping_cost = 0.0
    exp_late = 0.0
    allocations = []
    fac_shipped = {f: 0.0 for f in fac_names}
    mode_shipped = {k: 0.0 for k in MODES}

    for j, (f, m, k) in enumerate(x_keys):
        qty = float(sol[n_f + j])
        if qty > 1e-6:
            c_tot = qty * unit_cost[(f, m, k)]
            late_q = qty * late_prob[(m, k)]
            shipping_cost += c_tot
            exp_late += late_q
            fac_shipped[f] += qty
            mode_shipped[k] += qty
            allocations.append({
                "facility": f,
                "market": m,
                "shipping_mode": k,
                "orders": round(qty, 2),
                "unit_cost": unit_cost[(f, m, k)],
                "shipping_cost": round(c_tot, 2),
                "late_fraction": late_prob[(m, k)],
                "expected_late_orders": round(late_q, 2),
            })

    facility_usage = []
    for f in fac_names:
        cap = caps[f]
        used = fac_shipped[f]
        facility_usage.append({
            "facility": f,
            "open": y_sol[f],
            "capacity": cap,
            "shipped_orders": round(used, 2),
            "utilization": (used / cap) if cap > 0 else 0.0,
            "fixed_cost_incurred": fcs[f] * y_sol[f],
        })

    achieved_late = exp_late / total_demand
    achieved_ot = 1.0 - achieved_late

    return {
        "scenario": scenario_name,
        "status": "Optimal",
        "service_target": service_target,
        "available_capacity": avail_cap,
        "total_cost": round(fixed_cost + shipping_cost, 2),
        "fixed_cost": round(fixed_cost, 2),
        "shipping_cost": round(shipping_cost, 2),
        "open_facilities": open_facs,
        "num_open": len(open_facs),
        "expected_late_orders": round(exp_late, 2),
        "achieved_late_rate": achieved_late,
        "achieved_on_time_rate": achieved_ot,
        "max_achievable_on_time": max_achievable_service,
        "infeasibility_reason": "",
        "allocations": allocations,
        "facility_usage": facility_usage,
        "mode_mix": {k: round(v, 2) for k, v in mode_shipped.items()},
    }


# ---------------------------------------------------------------------------
# Main Execution Pipeline (Stages 1 to 4)
# ---------------------------------------------------------------------------
def run_all(xlsx_path: str, output_json: str = None):
    stage1 = load_and_explore(xlsx_path)
    inputs = build_inputs(stage1)

    # Stage 3: Optimal MILP & Benchmarks
    opt_60 = solve_distribution_milp(
        inputs, service_target=0.60, scenario_name="MILP Optimal (60% On-Time Target)"
    )
    cheapest_mode = solve_distribution_milp(
        inputs, service_target=0.0, allowed_modes=["Standard Class"],
        scenario_name="Benchmark: Cheapest-Mode Allocation (Standard Class)"
    )
    hist_mode_mix = solve_distribution_milp(
        inputs, service_target=0.0, enforce_hist_mode_mix=True,
        scenario_name="Benchmark: Historical Mode Mix (Optimal Facilities)"
    )

    # Stage 4: Required Service Targets (80%, 85%, 90%, 95%)
    required_targets = []
    for tgt in [0.80, 0.85, 0.90, 0.95]:
        required_targets.append(
            solve_distribution_milp(
                inputs, service_target=tgt,
                scenario_name=f"Service Target {int(tgt*100)}%"
            )
        )

    # Stage 4: Feasible Empirical Sensitivity Sweep
    feasible_sweep = []
    for tgt in [0.50, 0.55, 0.60, 0.6015]:
        label = f"Feasible Sweep {tgt*100:.2f}%" if tgt == 0.6015 else f"Feasible Sweep {int(tgt*100)}%"
        feasible_sweep.append(
            solve_distribution_milp(inputs, service_target=tgt, scenario_name=label)
        )

    # Stage 4: Capacity Disruption Scenarios (tested at 60% feasible service target)
    disruptions = [
        solve_distribution_milp(
            inputs, service_target=0.60,
            capacity_overrides={"DC_EU": 13000},
            scenario_name="Disruption A: DC_EU 50% Capacity Cut (60% Target)"
        ),
        solve_distribution_milp(
            inputs, service_target=0.60,
            capacity_overrides={"DC_EU": 0},
            scenario_name="Disruption B: DC_EU Complete Outage (60% Target)"
        ),
        solve_distribution_milp(
            inputs, service_target=0.60,
            capacity_overrides={"DC_EU": 0, "DC_APAC": 0},
            scenario_name="Disruption C: Dual Hub Outage DC_EU + DC_APAC (60% Target)"
        ),
    ]

    # Required operational late-rate reduction gap to reach 80/85/90/95%
    emp_best_late = 1.0 - opt_60["max_achievable_on_time"]
    sla_gap = []
    for tgt in [0.80, 0.85, 0.90, 0.95]:
        req_late = 1.0 - tgt
        sla_gap.append({
            "target_on_time": tgt,
            "max_allowed_late_rate": req_late,
            "current_best_late_rate": emp_best_late,
            "required_pp_reduction": emp_best_late - req_late,
            "required_relative_reduction": (emp_best_late - req_late) / emp_best_late,
        })

    results = {
        "stage1": {
            "total_orders": int(inputs["total_demand"]),
            "late_flag_mismatches": stage1["mismatch_count"],
            "sparse_region_groups_under_30": stage1["sparse_region_groups"],
            "market_demand": stage1["market_demand"].to_dict(orient="records"),
            "mode_summary": stage1["mode_summary"].to_dict(orient="records"),
            "mm_summary": stage1["mm_summary"].to_dict(orient="records"),
        },
        "stage2": {
            "facilities": FACILITIES,
            "base_lane_costs": BASE_LANE_COSTS,
            "mode_multipliers": MODE_MULTIPLIERS,
        },
        "stage3": {
            "milp_optimal_60": opt_60,
            "cheapest_mode_benchmark": cheapest_mode,
            "historical_mix_benchmark": hist_mode_mix,
        },
        "stage4": {
            "required_targets": required_targets,
            "feasible_sweep": feasible_sweep,
            "disruptions": disruptions,
            "sla_gap": sla_gap,
        },
    }

    # Print concise console summary
    print("=" * 72)
    print("SERVICE-ORIENTED DISTRIBUTION NETWORK MILP - SUMMARY")
    print("=" * 72)
    print(f"Total Demand: {inputs['total_demand']:,} orders across {len(MARKETS)} markets")
    print(f"Max Achievable On-Time Rate (Empirical): {opt_60['max_achievable_on_time']:.2%}")
    print("-" * 72)
    for res in [opt_60, cheapest_mode, hist_mode_mix] + required_targets + disruptions:
        if res["status"] == "Optimal":
            print(
                f"{res['scenario']:<56} | {res['status']:<10} | "
                f"Total: ${res['total_cost']:>10,.0f} | "
                f"On-Time: {res['achieved_on_time_rate']:>6.2%} | "
                f"Open: {', '.join(res['open_facilities'])}"
            )
        else:
            print(
                f"{res['scenario']:<56} | {res['status']:<10} | {res['infeasibility_reason']}"
            )
    print("=" * 72)

    if output_json:
        Path(output_json).parent.mkdir(parents=True, exist_ok=True)
        with open(output_json, "w", encoding="utf-8") as f:
            json.dump(results, f, indent=2)
        print(f"Saved detailed results to {output_json}")

    return results


if __name__ == "__main__":
    default_paths = [
        "data/Order_Level_Data.xlsx",
        "Order_Level_Data.xlsx",
    ]
    if len(sys.argv) > 1:
        data_path = sys.argv[1]
    else:
        data_path = next((p for p in default_paths if os.path.exists(p)), default_paths[-1])

    out_json = sys.argv[2] if len(sys.argv) > 2 else None
    run_all(data_path, out_json or "results/results.json")
