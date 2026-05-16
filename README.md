# Wide-swath altimetry reveals pervasive high-water flow impediment in global rivers

This repository contains the full processing pipeline supporting the paper (in review):

> **Wide-swath altimetry reveals pervasive high-water flow impediment in global rivers**

The code processes SWOT (Surface Water and Ocean Topography) satellite raster imagery to extract reach-scale water surface elevation (WSE) and water surface slope (WSS) time series across global river reaches, then detects and quantifies backwater-driven stage rise.

---

## Overview

The pipeline follows three sequential stages:

1. **WSE Retrieval** — Node-scale WSE extracted from SWOT raster tiles at 1-km intervals along SWORD v17b reach centerlines, using an HPC cluster.
2. **Spatial Filtering and Slope Estimation** — A 5-reach window spatial filter removes terrain-induced WSE anomalies; reach-scale slopes and WSS–WSE correlations are then computed.
3. **Backwater Analysis** — Reaches with negative WSS–WSE correlation are identified as backwater-affected; backwater-driven WSE rise is quantified by aligning water surface profiles against an upstream normal reference.

A Monte Carlo simulation validates the robustness of WSS variability and flow impediment signatures against observation noise.

---

## Repository Structure

```
global_river_calculation_HPC/     # Stage 1: HPC-based WSE extraction
  SWOT_cal_main_ts1000.py         # Main entry point (run via SLURM or directly)
  reach_processing_utils.py       # Per-reach worker: WSE extraction, slope computation
  raster_mask.py / raster_prep.py / raster_input.py / raster_process.py
  submit_jobs.py / job_template.sh

refined_spatial_filtering/        # Stage 2: spatial filtering + slope estimation
  second_step_filtering_spatial_infused.ipynb   ← primary notebook

backwater_calculation/            # Stage 3: backwater detection and quantification
  reach_backwater_wse_calculation.ipynb         ← primary notebook

data_validation/                  # In-situ validation
  spatial_matching.ipynb                        ← WSE anomaly validation
  spatial_matching - datum.ipynb                ← absolute WSE validation

monte_carlo_simulation/           # Uncertainty validation
  monte_carlo_simulation.ipynb                  ← primary notebook

figure_plotting/                  # Result visualization
  reach_visualization_basic.ipynb
  reach_backwater_wse_visualization.ipynb
```

---

## Environment

**Python version:** 3.13.12

Key packages (see `environment.yml` for the full pinned list):

| Category | Packages |
|---|---|
| Geospatial | `geopandas`, `rasterio`, `rioxarray`, `shapely`, `pyproj`, `cartopy` |
| Array / data | `numpy`, `xarray`, `pandas`, `netCDF4` |
| Statistics | `scipy`, `scikit-learn`, `statsmodels` |
| Visualization | `matplotlib`, `seaborn`, `cartopy` |
| HPC / parallel | `multiprocessing`, `tqdm` |

To reproduce the environment:
```bash
conda env create -f environment.yml
```

---

## Data Requirements

The scripts expect the following directory layout relative to this repository:

```
../SWOT_raster_file/
    Raster_L2_VersionC/combined_tif/basin{N}/   ← converted GeoTIFF tiles (VersionC)
    Raster_L2_VersionD/combined_tif/basin{N}/   ← converted GeoTIFF tiles (VersionD)
../utilities_file/
    basin_reach_shp/Basin_{N}_reaches.shp       ← SWORD v17b reach shapefiles per basin
    SWORD_database/                             ← SWORD v17b NetCDF files (for ice flags)
    wet_season.nc                               ← global wet season indicator
../result/basin{N}/                             ← output pickle files and logs
```

SWOT raster data are available from [NASA Earthdata](https://earthdata.nasa.gov/). River network data are from [SWORD v17b](https://www.swordexplorer.com/).

---

## Running the Pipeline

### Stage 1 — WSE Retrieval (HPC)

The main computation is performed by `SWOT_cal_main_ts1000.py`. On a SLURM cluster, `submit_jobs.py` generates per-chunk job scripts and submits them via `sbatch` — each submitted job internally runs `SWOT_cal_main_ts1000.py` for a specific reach range. Configure `BASIN_INDEX`, `START_INDEX`, `END_INDEX`, and `CHUNK_SIZE` at the top of `submit_jobs.py` before submission.

For a local test run (single basin, small reach range):
```bash
cd global_river_calculation_HPC/
python SWOT_cal_main_ts1000.py \
    --basin_index=2 \
    --reach_start_index=0 \
    --reach_end_index=100 \
    --use_core_num=4
```

**Output:** `../result/basin{N}/reach_result_{start}-{end}.pkl` — a list of per-reach dicts containing node-scale WSE matrices (nodes × dates).

### Stage 2 — Spatial Filtering and Slope Estimation

Open and run **`refined_spatial_filtering/second_step_filtering_spatial_infused.ipynb`**.

This notebook:
1. Loads the Stage 1 pickle output for a given basin.
2. Applies the **5-reach window spatial filter**: for each observation, fits a linear water surface profile over a window of up to 5 consecutive reaches using robust linear regression (RLM); observations falling outside a ±1.5 × slope × window-length band are removed; a Hampel filter is then applied to residuals within the focal reach.
3. Calls `update_reach_result` (from `reach_processing_utils.py`) to fit reach-scale WSS per pass, compute seasonal and overall WSS variability, WSE statistics, and WSS–WSE Pearson correlations (monthly aggregation).

**Output:** 
- `reach_result_{basin}_step2.pkl` — enriched per-reach dicts with slope time series, WSS–WSE correlations, and monthly aggregates. These basin-level files are merged into a single global `reach_result_globe.pkl` before Stage 3.
- `reach_result_globe.shp` — shapefile for GIS visualization

![SWOT raster processing and slope estimation workflow](SWOT_raster_processing.png)

### Stage 3 — Backwater Analysis

Open and run **`backwater_calculation/reach_backwater_wse_calculation.ipynb`**.

This notebook loads the global merged pickle and:
1. Identifies **backwater-affected reaches** by negative WSS–WSE Pearson correlation (≥ 5 valid monthly values required).
2. Searches **upstream** from each backwater reach for the nearest positively-correlated (normal) reach, up to 70 km; search stops at dam reaches (`reach_id` ending in `4`).
3. Aligns the reference (lowest) water surface profile at the normal reach and computes the **elevation offset** at the backwater reach as the backwater-driven WSE rise.
4. Aggregates rise to monthly medians; reports maximum monthly rise per reach.

**Output:**
- `reach_backwater_result_globe.pkl` — per-reach backwater result list
- `reach_result_globe_backwater.shp` — shapefile for GIS visualization

![Backwater detection and quantification workflow](backwater_calculation.png)

### In-Situ Validation

Open and run the two notebooks in `data_validation/`:

- **`spatial_matching.ipynb`** — validates WSE **anomalies** (mean-subtracted): SWOT-derived WSE anomalies are compared against in-situ river gauge stations (USGS + Canadian MSC). Each gauge is spatially matched to the nearest SWOT reach by buffering reach centerlines by 0.8× reach width; anomaly time series are compared for all coincident overpass dates at both reach-scale (median of valid nodes) and point-scale (nearest node).

- **`spatial_matching - datum.ipynb`** — validates **absolute WSE**: gauge readings are converted to EGM2008 ellipsoidal heights via datum transformation and compared directly against SWOT absolute WSE.

**Output:** `matched_info.pkl` — per-gauge validation results (matched WSE time series, RMSE, CC).

### Monte Carlo Uncertainty Assessment

Open and run **`monte_carlo_simulation/monte_carlo_simulation.ipynb`**.

Runs 100 simulations in which Gaussian noise (decomposed into random σ_rand and systematic σ_sys components, with σ_tot = 0.27 m) is superimposed on observed WSE time series. The simulated WSS variability and WSS–WSE correlations are compared against reported values to assess robustness. Executed in parallel via `multiprocessing.Pool`.

---

## Result files

All output datasets — including the global WSE and WSS dataset (Stage 2), the backwater detection and quantification results (Stage 3), in-situ validation matchups, and Monte Carlo simulation outputs — are archived at:

> **Zenodo:** https://doi.org/10.5281/zenodo.20230012

Results of China and the United States are individually provided for region-specific usage. 