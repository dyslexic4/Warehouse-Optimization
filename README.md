# Warehouse Location Optimizer

Suggests where to build **new warehouses** in a city, given your existing warehouse locations, population
density, land cost and expected profit. The problem is formulated as a **QUBO** (the standard input format
for quantum optimizers) and solved with simulated annealing, exact search, or a simulated **QAOA** quantum circuit.

![Python](https://img.shields.io/badge/python-3.10%2B-blue)

<p align="center">
  <img src="docs/demo_map.png" width="560" alt="Demo output: selected sites (stars) vs existing warehouses (squares) over a demand heatmap">
</p>
<p align="center"><sub>Demo output on <b>synthetic</b> data: new sites (green stars) are placed where demand is not already served by existing warehouses (blue squares).</sub></p>

## Features

- **Facility-location model as a QUBO**: profit vs. land cost, cannibalization between nearby new sites, minimum spacing, and exactly *K* new warehouses.
- **Existing warehouses are respected**: demand they already serve is not counted again for a new site.
- **Three interchangeable solvers** on the same matrix: simulated annealing, exact search, QAOA.
- **Quantum tooling**: dependency-free QAOA statevector simulator (constraint-preserving mixer), QUBO-to-Ising conversion, and a Qiskit circuit builder with a cross-check against Qiskit's simulator.
- **Real-data pipeline**: WorldPop population GeoTIFF or CSV, optional OpenStreetMap zoning exclusions, land-cost interpolation from your own prices (or a distance-to-centre proxy), results as CSV plus a map.
- **Self-tests**: the QUBO expansion is verified against the written-out objective; `run_tests.py` runs everything end to end.

## How it works

One binary variable per candidate site (`x_i = 1` means build there). Minimize:

```
H(x) = - sum_i  s_i x_i                      profit minus annualized land + build cost
       + alpha * sum_{i<k} o_ik x_i x_k      two new sites sharing customers cannibalize each other
       + lam   * (sum_i x_i - K)^2           build exactly K sites
       + M     * sum_{close pairs} x_i x_k   keep new sites at least min_spacing apart
```

- `s_i` comes from the demand a site can capture (population with distance decay, minus demand already covered by existing warehouses) minus its cost.
- `o_ik` is the catchment overlap between candidate sites *i* and *k*.
- Since `x_i^2 = x_i`, everything expands into one matrix `Q` with energy `x^T Q x`.

```
City data ─> demand grid ─> candidate sites + scores ─> QUBO matrix Q ─> solver ─> CSV + map
(population, warehouses,    (zoning filter, cost,       (warehouse_qubo.py)  sa / exact / qaoa
 land prices)                shortlist)
```

## Project structure

```
WarehouseOptimization/
├── README.md
├── requirements.txt
├── config_template.yaml   settings for your city (copy and edit)
├── warehouse_qubo.py      QUBO formulation, annealing and exact solvers
├── quantum_solver.py      QAOA simulator, Ising conversion, Qiskit circuit builder
├── city_loader.py         real data -> model -> solver -> results (the program you run)
├── check_qiskit.py        optional: verify the QAOA circuit against Qiskit
├── run_tests.py           all self-tests plus an end-to-end demo
├── docs/demo_map.png
└── data/                  put your input files here (see data/README.md)
```

All `.py` files must stay in the same folder.

## Installation

```bash
git clone https://github.com/<your-username>/warehouse-optimization.git
cd warehouse-optimization
python -m venv .venv && source .venv/bin/activate      # optional
pip install -r requirements.txt
python run_tests.py                                    # should end with: ALL TESTS PASSED
```

Required packages: `numpy scipy pandas pyyaml matplotlib`. Optional: `rasterio` (GeoTIFF input),
`osmnx` (OpenStreetMap), `qiskit` (circuit export and cross-check).

## Quick start (no downloads)

```bash
python city_loader.py --make-demo demo
```

Creates synthetic inputs in `demo/`, runs the full pipeline and writes `demo/results/map.png` and
`demo/results/selected_sites.csv`. The demo population is invented (it only sits near Gurugram's
coordinates), so its output is for checking the pipeline, not for real decisions.

## Run on a real city

1. **Population**: download your area's WorldPop GeoTIFF (people per grid cell, 1 km is fine) from [hub.worldpop.org](https://hub.worldpop.org) and save it as `data/population.tif`. A CSV with `lat,lon,population` also works.
2. **Existing warehouses**: create `data/warehouses.csv` with columns `lat,lon` (see `data/warehouses_example.csv`).
3. **Land prices** (optional): `data/land_cost.csv` with `lat,lon,rate_per_sqm`, then set `land_cost_csv` in the config. Without it, a distance-to-centre **proxy** is used and the output says so.
4. Copy `config_template.yaml`, set `bbox` (`[min_lat, min_lon, max_lat, max_lon]`), `K` and the `econ` numbers.
5. Run:

```bash
python city_loader.py --config config_template.yaml
```

Outputs (in `results/`): `selected_sites.csv` (lat, lon, revenue, cost, net per year) and `map.png`.

## Configuration

| Key | Meaning |
|---|---|
| `bbox` / `use_osm` | City extent; `use_osm: true` fetches it plus no-build zones from OpenStreetMap |
| `population`, `existing_warehouses`, `land_cost_csv` | Input files (paths relative to the config) |
| `grid_km` | Size of each demand cell / candidate site |
| `solver` | `sa`, `exact` or `qaoa` |
| `n_candidates` | Shortlist size for `sa` / `exact`; `qaoa.n_candidates` for QAOA |
| `model.K` | Number of new warehouses |
| `model.tau` | Service-radius scale in km (distance decay) |
| `model.min_spacing` | Minimum km between two new warehouses |
| `model.alpha` | Cannibalization strength |
| `econ.*` | Plot size, build cost, payback years, proxy land-price parameters, profit per person |

## Solvers

| `solver` | Use for | Notes |
|---|---|---|
| `sa` | Real runs, any size | Simulated annealing plus swap polish; matched the exact optimum in all tested cases (18, 22 and 50 candidate sites) |
| `exact` | Tiny shortlists | Brute force over all K-site combinations |
| `qaoa` | Studying the quantum method | Simulated on your computer, about 16 candidate sites at most (runtime doubles per extra site); also prints a comparison with the classical solvers |

Example (`solver: qaoa`, 12 candidates, synthetic data):

```
QAOA (xy mixer, 3 layers, 12 qubits): valid samples 100%, P(optimal layout)=0.021 vs random 0.0045, matched exact optimum: True
```

The default `xy` mixer keeps every measured layout at exactly K sites. The textbook `x` mixer
must learn that rule from the penalty term and performs much worse at low depth.

## Limitations

- **No quantum speed-up.** QAOA is simulated on a classical computer, so it is slower than the classical solvers and limited to about 16 sites. At 16 qubits the result was in the top 0.05% of layouts but not always the exact optimum. This project is for developing and validating the quantum method. Current quantum hardware does not beat classical solvers on a problem of this size.
- **The `xy` mixer exists only in the simulator.** The Qiskit circuit builder covers the textbook `x` mixer.
- **Not yet verified on real inputs:** the OpenStreetMap fetch, the GeoTIFF reader, the Qiskit export (`check_qiskit.py`) and `solve_dwave` were written but could not be run in the offline development environment. Everything else is covered by `run_tests.py`.
- **Economics are placeholders.** The land-cost proxy, build cost and `profit_per_capita_inr: auto` (which scales profit so a good site earns 1.5x its cost) make results relative rankings, not rupee forecasts. Supply real figures.
- Distances are straight-line, not road travel time, and population stands in for demand.

## Roadmap

- Road-network travel times (OSMnx)
- Budget constraint instead of a fixed K
- Real land-price datasets
- Interactive Folium map
- Run QAOA on Qiskit simulators and hardware

## Data sources and attribution

- Population: [WorldPop](https://www.worldpop.org) (check the dataset page for its license and citation).
- Zoning (optional): map data © [OpenStreetMap](https://www.openstreetmap.org/copyright) contributors, ODbL.

## License

No license has been chosen yet. Add a `LICENSE` file (for example MIT) before sharing publicly.
