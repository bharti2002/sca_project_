# Service-Oriented Distribution Network Optimization (MILP)

Project 2/6 – Supply Chain Analytics (PGDM). A mixed-integer linear program that allocates 62,897 DataCo orders across candidate regional distribution centers and four shipping modes at minimum cost, subject to an on-time delivery target.

> **Teaching scenario.** Facility locations, capacities, fixed costs and lane costs are **assumed** inputs (the DataCo dataset does not contain them). Results are not actual company savings.

## Key results
| Item | Result |
|---|---|
| Optimal network | 3 hubs (DC_EU, DC_APAC, DC_LATAM), 100% Standard Class |
| Total cost | $1,493,297 (fixed $670,000 + shipping $823,297) |
| vs. historical mode mix (same hubs) | -$221,142 (-12.9%), 10,985 fewer late orders |
| Max achievable on-time rate | 60.15% (so 80/85/90/95% targets are infeasible) |
| DC_EU outage | +$186,091 (+12.5%); DC_EU + DC_APAC outage is infeasible |

## Method (stages)
1. **Exploration** – late flag from actual vs. scheduled days; market x mode sample counts.
2. **Inputs** – demand, capacities, fixed costs, lane cost x mode multiplier, empirical late fractions (no facility-specific delay).
3. **MILP** – binary facility variables, shipment variables by facility/market/mode; demand, capacity and expected-late constraints; benchmarks vs. cheapest-mode and historical mix.
4. **Scenarios** – 80/85/90/95% targets, 50-60.15% sweep, capacity disruptions.
5. **Recommendations** – see `docs/ServiceOrientedDistributionNetworkReport.pdf`.

## Run
```bash
pip install -r requirements.txt
# download the DataCo cleaned order-level file and place it at data/Order_Level_Data.xlsx
python service_network_milp.py data/Order_Level_Data.xlsx results/results.json
```
The input file needs a sheet named `Table` with columns: `Order Id`, `Market`, `Order Region`, `Shipping Mode`, `Scheduled Days`, `Actual Days`, `Late Flag`, `Total Quantity`.

## Repository layout
```
service_network_milp.py   # full pipeline (Stages 1-4)
docs/                     # report (PDF) and results workbook (XLSX)
data/                     # put Order_Level_Data.xlsx here (git-ignored)
results/                  # JSON output
```

## Data
DataCo Smart Supply Chain dataset (Kaggle), cleaned to 62,897 non-canceled orders (2015-2018). The raw data is not redistributed here; follow the dataset's Kaggle license.
