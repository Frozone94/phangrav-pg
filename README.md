# PhanGrav - PG

Physics-constrained continuous-time spatiotemporal forecasting and prescriptive Counter-UAS allocation over H3 Resolution 8 hexagonal grids.

## Five-Phase Architecture

| Phase | Report Section | Module(s) | Summary |
| --- | --- | --- | --- |
| **1. Bayesian Confidence Gating** | Report §3–§4 | `src/phangrav/models/bayesian.py` | Scores Tier 1 OSINT claims against Tier 2 telemetry (`thermal`, `sar`, `adsb`) via 3D spatio-temporal Mahalanobis distance in log-odds space. Applies cloud-cover occlusion penalties to thermal observations (`sar` stays cloud-penetrating) and civilian-airport clutter masking to `adsb`. |
| **2. Geospatial Discretization & Features** | Report §2, §5.1 | `src/phangrav/geo/h3_grid.py`, `src/phangrav/geo/features.py` | Discretizes the theater into H3 Resolution 8 cells (`h3` v4 API) with tangent-plane local km projections, cyclical hour-of-day encoding, Z-score normalization, and toggleable terrain, meteorology, and infrastructure feature tensors. |
| **3. Hybrid Directed Graph & Impedance** | Report §5.1–§5.2 | `src/phangrav/geo/impedance.py`, `src/phangrav/models/spatial.py` | Builds directed Boltzmann conductance `W_eff = exp(-clamp(W_ij / tau_imp, -10, 10))` and sparse random-walk diffusion `A_tilde = D^-1 W_eff`, fused with learnable adaptive adjacency `A_apt` (`gamma * A_tilde + (1 - gamma) * A_apt`) using chunked sparse top-`k` edges above `sparse_topk_threshold`. |
| **4. Continuous-Time Neural ODE & Hawkes** | Report §5.3, §6 | `src/phangrav/models/ode.py`, `src/phangrav/models/hawkes.py` | Evolves latent threat state through a spectral-norm-constrained Lipschitz RK4 ODE (`torchdiffeq`) and models bursty continuous-time arrivals via causal multi-class Hawkes intensity recursion with exact closed-form excitation integrals and optional L1 shrinkage on extended impedance parameters. |
| **5. Prescriptive Convex Allocation** | Report §7 | `src/phangrav/optimization/allocator.py` | Maximizes multi-class diminishing-returns utility `sum_i C_i * sum_c (1 - exp(-kappa_c * a_i)) * lambda_c[i]` subject to `sum_i a_i <= B, a_i >= 0`. Uses **`scipy.optimize` + exact KKT dual water-filling** as the default required solver (`backend="scipy"`); **`phangrav[cvxpy]`** is an optional extra (`backend="cvxpy"`). |

### Notation Conventions

- **`psi`** (`psi_ij = phi_ij - phi_wind_from`): wind-to-heading angle between flight bearing `phi_ij` and meteorological wind-from azimuth `phi_wind_from`. Pure headwind (`psi = 0`) yields `cos(psi) = +1` (maximum impedance); pure tailwind (`psi = pi`) yields `cos(psi) = -1` (assist).
- **`theta`**: hour-of-day in `[0, 24)`, mapped to cyclical features `(sin(2*pi*theta/24), cos(2*pi*theta/24))`.

## Repository Layout

```text
phangrav/
├── .github/workflows/ci.yml
├── pyproject.toml
├── requirements.txt
├── scripts/
│   └── benchmark.py
├── src/phangrav/
│   ├── __init__.py
│   ├── config.py
│   ├── pipeline.py
│   ├── adapters/
│   │   ├── __init__.py
│   │   ├── base.py
│   │   ├── schemas.py
│   │   └── synthetic.py
│   ├── geo/
│   │   ├── __init__.py
│   │   ├── h3_grid.py
│   │   ├── features.py
│   │   └── impedance.py
│   ├── models/
│   │   ├── __init__.py
│   │   ├── bayesian.py
│   │   ├── spatial.py
│   │   ├── ode.py
│   │   └── hawkes.py
│   └── optimization/
│       ├── __init__.py
│       └── allocator.py
└── tests/
```

## Swapping Data Adapters

All ingestion passes through [`BaseAdapter`](src/phangrav/adapters/base.py) and strict Pydantic v2 schemas in [`schemas.py`](src/phangrav/adapters/schemas.py). To replace `SyntheticAdapter` with a live feed, subclass `BaseAdapter` and implement:

- `get_hex_cells() -> list[str]`
- `get_static_layer() -> StaticLayer`
- `get_weather_grid() -> WeatherGrid`
- `get_drone_profiles() -> dict[DroneClass, DroneProfile]`
- `get_events() -> list[EventRecord]`
- `get_telemetry_pings() -> list[TelemetryPing]`

Optionally override `get_time_horizon_hours() -> float` (defaults to `max(timestamp_hours) + 1.0`) and `get_true_class_intensities()` (returns `None` for live feeds). Call `adapter.load_scenario()` to produce a validated `ScenarioBundle`.

Evaluation-only fields (`EventRecord.is_ground_truth`, `TelemetryPing.is_civilian_clutter`, `ScenarioBundle.true_class_intensities`) are strictly excluded from model inference and gating.

## Feature Flags

All toggles live in [`FeatureFlags`](src/phangrav/config.py) (default: `True`) and can be ablated via `FeatureFlags().with_disabled(...)` or `with_enabled(...)`:

| Group | Flag | Role |
| --- | --- | --- |
| **Core physics** | `use_elevation` | Bare-earth DEM positive climb penalty `max(0, E_j - E_i)` |
| **Core physics** | `use_wind` | Synoptic wind speed/direction features and `(v_wind)^2 * cos(psi_ij)` drag term |
| **Topology** | `use_dsm_buildings` | Urban DSM building height obstacle impedance |
| **Topology** | `use_vegetation` | Forest/canopy vegetation density impedance |
| **Topology** | `use_land_cover` | One-hot `LandCoverClass` features and traversal cost offset |
| **Meteorology** | `use_pressure` | Barometric pressure anomaly feature and impedance term |
| **Meteorology** | `use_precipitation` | Precipitation rate (`mm/h`) feature and impedance term |
| **Meteorology** | `use_humidity` | Relative humidity feature and impedance term |
| **Meteorology** | `use_temperature` | Ambient temperature deviation feature and impedance term |
| **Meteorology** | `use_cloud_cover` | Cloud fraction feature, impedance term, and thermal occlusion input |
| **Infrastructure** | `use_roads` | Arterial road proximity staging prior |
| **Infrastructure** | `use_critical_infra` | Critical infrastructure target value (`criticality`) prior |
| **Infrastructure** | `use_airports` | Civilian and military airport proximity features and clutter input |
| **Gating** | `use_cloud_occlusion_penalty` | Inflates thermal variance/clutter and reduces reliability under cloud cover |
| **Gating** | `use_airport_adsb_clutter_mask` | Suppresses routine civilian ADS-B corroboration and boosts clutter density near civilian airports |

## Commands

### 1. Run Unit Tests

```bash
pytest -v
```

### 2. Run Benchmark Suite

```bash
python scripts/benchmark.py --output-dir benchmark_results
```

Supports configurable seeds, rolling-origin lookback windows (`30,90,180,365` days), regime-tagged prior pretraining + recent-regime fine-tuning, and multi-horizon (`24h`, `72h`, `168h`) Top-10 H3 rank overlap:

```bash
python scripts/benchmark.py \
  --seeds 5 \
  --epochs 35 \
  --workers 4 \
  --lookback-days 30,90,180,365 \
  --horizons 24,72,168 \
  --rolling-origins 1 \
  --regime-prior-finetune \
  --output-dir benchmark_results
```

Runs the five benchmark questions (**Q1–Q5**) plus rolling-origin multi-horizon evaluation and writes atomically verified artifacts under `benchmark_results/`:
- **Q1**: Asymmetric directed Boltzmann impedance and adaptive adjacency (`A_apt`) lift vs. symmetric/physics-only baselines, plus `24h`/`72h`/`168h` Top-10 H3 rank overlap.
- **Q2**: Phase 1 Bayesian gating precision/recall under OSINT disinformation, cloud-cover thermal occlusion, and civilian-airport ADS-B clutter.
- **Q3**: Feature-group ablation and L1 physical-scale shrinkage separating high-ROI terrain/weather/infrastructure signals from low-ROI noise feeds.
- **Q4**: Class-conditioned vs. pooled single-profile modeling impact on intensity forecasting and allocation utility.
- **Q5**: Downstream Counter-UAS allocation shift magnitude separated from sign-aware realized utility delta (`KEEP`, `DROP_HARMFUL`, `REVIEW_SHIFT_NEUTRAL`, `CANDIDATE_DROP`).
- **Rolling-origin horizons**: `30/90/180/365d` lookbacks + optional regime-tagged prior & fine-tune across `24h`, `72h`, and `168h` horizons.
- **Stability & scaling checks**: zero-NaN gradient/loss verification across training, non-empty verified `benchmark_results.csv`, and sparse graph memory scaling on large H3 `k_ring` grids.

### 3. Build Standalone Wheel

```bash
python -m build --wheel
```

### 4. Download Primary Offline Wheelhouse (Default PyPI PyTorch with CUDA)

> **Compatibility note:** `requirements.txt` pins `torch==2.12.1`, `torch-geometric==2.8.1`, and `torchdiffeq==0.2.5` (and `pyproject.toml` caps `torch>=2.9,<2.16`) because PyTorch 2.16.0 removed `torch.jit.script`, which `torch-geometric` still references on import.

```bash
python -m pip download -r requirements.txt -d ./wheelhouse
```

### 5. Download Lightweight CPU-Only Offline Wheelhouse (Laptop / CI / Offline Checks)

```bash
python -m pip download -r requirements.txt --extra-index-url https://download.pytorch.org/whl/cpu -d ./wheelhouse
```

### 6. Copy Built Wheel and Generate SHA-256 Checksums

```bash
cp dist/phangrav-*.whl ./wheelhouse/
(cd wheelhouse && sha256sum *.whl) > wheelhouse/SHA256SUMS
```

### 7. Verify Wheelhouse Checksums

```bash
(cd wheelhouse && sha256sum -c SHA256SUMS)
```

### 8. Install Completely Offline into a Clean Virtual Environment

```bash
python -m venv .venv-offline && .venv-offline/bin/python -m pip install --no-index --find-links=./wheelhouse phangrav
.venv-offline/bin/python -c "import phangrav; print(phangrav.__version__)"
```

## Optional Convex Solver Extra

The default required solver (`backend="scipy"`) uses `scipy.optimize` and exact KKT dual water-filling. To enable the optional `cvxpy` backend (`backend="cvxpy"`):

```bash
python -m pip install "phangrav[cvxpy]"
```
