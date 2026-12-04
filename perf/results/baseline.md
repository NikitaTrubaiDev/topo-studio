# TopoStudio 3D Solver Performance Baseline

- **Generated:** 2026-12-04T13:02:11.452Z
- **Git HEAD:** `d2974ba`
- **CPU:** AMD Ryzen 9 8940HX with Radeon Graphics         (32 logical threads)
- **Node:** v26.13.1
- **Engine:** WASM SIMD128 (single-threaded), exact 3D Implicit (Skeletal Bionic) worker path
- **Rerun command:** `node perf/run.mjs`

## 1. Scenario Summary (Medians across runs)

| Scenario | Active Grid (Elems) | LCs | Runs (CPU%) | Setup (ms) | Median Iter (ms) | Mean Iter (ms) | Prep % | Solve % | Sens % | Filter % | Update % | Stress % | Other % | PCG iters (med / max) | Peak RSS / WASM (MB) |
|---|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|---:|
| droneFrame_studio_20 | 56×16×56 (50,176) | 7 | 2 (9%,2%) | 2464 | 1338.2 | 1283.0 | 4.5% | 90.0% | 0.2% | 0.2% | 0.2% | 4.9% | 0.0% | 7.0 / 12 | 668 (Δ386) / 65 |
| droneFrame_ultra_20 | 36×12×36 (15,552) | 7 | 2 (2%,8%) | 949 | 328.4 | 316.3 | 4.4% | 88.1% | 0.4% | 0.2% | 0.3% | 6.5% | 0.0% | 7.5 / 11 | 389 (Δ182) / 21 |
| cantilever3d_studio_old_87x43x87_20 | 87×43×87 (325,467) | 1 | 2 (2%,3%) | 286 | 1363.0 | 1454.6 | 12.5% | 70.7% | 0.6% | 5.5% | 3.8% | 6.9% | 0.0% | 4.0 / 7 | 702 (Δ507) / 316 |
| cantilever3d_studio_new_88x40x88_20 | 44×20×44 (38,720) | 1 | 2 (1%,1%) | 134 | 143.2 | 154.3 | 34.3% | 51.4% | 0.8% | 1.8% | 3.7% | 8.0% | 0.1% | 3.0 / 4 | 308 (Δ100) / 53 |
| cantilever3d_studio_new_88x40x88_fine_20 | 88×40×88 (309,760) | 1 | 2 (5%,4%) | 262 | 1234.5 | 1322.8 | 22.7% | 60.9% | 0.7% | 4.3% | 4.1% | 7.3% | 0.0% | 3.0 / 5 | 661 (Δ461) / 304 |
| aeroBracket_ultra_20 | 36×24×24 (20,736) | 6 | 2 (2%,3%) | 1879 | 614.7 | 612.9 | 3.4% | 91.7% | 0.2% | 0.2% | 0.2% | 4.2% | 0.0% | 13.0 / 17 | 442 (Δ234) / 28 |
| droneFrame_studio_full [coarse 1..40] | 56×16×56 (50,176) | 7 | 1 (8%) | 2472 | 1601.1 | 1521.8 | 3.9% | 91.3% | 0.2% | 0.2% | 0.3% | 4.1% | 0.0% | 9.0 / 15 | 950 (Δ746) / 395 |
| droneFrame_studio_full [fine 41..116] | 112×32×112 (401,408) | 7 | 1 (8%) | 3101 | 12747.5 | 13441.0 | 2.5% | 92.2% | 0.3% | 0.5% | 0.3% | 4.3% | 0.0% | 6.0 / 17 | 950 (Δ746) / 395 |

## 2. Setup Breakdown & Multigrid Hierarchy

| Scenario | WASM init (ms) | Preset/Voxel (ms) | Solver ctor (ms) | 1st-step MG build (ms) | Fine Transition + MG (ms) | Browser Preview Fine Simp3D (ms) | MG Levels / Coarsest DOFs / Galerkin |
|---|---:|---:|---:|---:|---:|---:|---|
| droneFrame_studio_20 | 1.1 | 395.6 | 2029.8 | 37.7 | — | 2813.7 | 56x16x56: L=3, coarseDOF=3375, gal=true |
| droneFrame_ultra_20 | 1.0 | 139.5 | 787.6 | 21.3 | — | 940.1 | 36x12x36: L=3, coarseDOF=1200, gal=true |
| cantilever3d_studio_old_87x43x87_20 | 1.1 | 3.9 | 119.5 | 161.8 | — | — | 87x43x87: L=4, coarseDOF=2178, gal=false |
| cantilever3d_studio_new_88x40x88_20 | 1.0 | 3.8 | 98.8 | 30.8 | — | — | 44x20x44: L=3, coarseDOF=2592, gal=true |
| cantilever3d_studio_new_88x40x88_fine_20 | 1.2 | 3.9 | 108.6 | 148.8 | — | — | 88x40x88: L=4, coarseDOF=2592, gal=true |
| aeroBracket_ultra_20 | 0.8 | 184.5 | 1668.7 | 25.3 | — | 1762.9 | 36x24x24: L=3, coarseDOF=1470, gal=true |
| droneFrame_studio_full | 0.9 | 386.8 | 2044.9 | 39.8 | 2945 + 156 | 2888.1 | 56x16x56: L=3, coarseDOF=3375, gal=true; 112x32x112: L=4, coarseDOF=3375, gal=true |

## 3. Stress-Overlay Timings

| Scenario | Active Grid | `calculateStress` (ms) | `stressSummary` (ms) | Solver Stress Total (ms) | Implicit SDF Cold (ms) | Implicit SDF Warm +Stress 2× (ms) | Implicit SDF Final +Stress (ms) | UI Drops Coarse Stress? |
|---|---|---:|---:|---:|---:|---:|---:|---|
| droneFrame_studio_20 | 56×16×56 (coarse) | 297.5 | 1.3 | 298.8 | 1959.5 | 1728.7 (224×64×224) | — (stays 2×) | YES |
| droneFrame_ultra_20 | 36×12×36 (coarse) | 96.3 | 0.4 | 96.7 | 659.9 | 688.6 (144×48×144) | 1348.8 (216×72×216) | YES |
| cantilever3d_studio_old_87x43x87_20 | 87×43×87 (fine) | 394.1 | 18.4 | 412.5 | 1544.0 | 1331.0 (174×86×174) | — (stays 2×) | no |
| cantilever3d_studio_new_88x40x88_20 | 44×20×44 (coarse) | 74.9 | 1.5 | 76.4 | 1222.6 | 1470.4 (176×80×176) | — (stays 2×) | YES |
| cantilever3d_studio_new_88x40x88_fine_20 | 88×40×88 (fine) | 505.1 | 18.9 | 524.0 | 1332.8 | 1370.7 (176×80×176) | — (stays 2×) | no |
| aeroBracket_ultra_20 | 36×24×24 (coarse) | 117.2 | 0.5 | 117.7 | 1116.5 | 878.9 (144×96×96) | 1736.8 (216×144×144) | YES |
| droneFrame_studio_full | 112×32×112 (fine) | 2265.0 | 9.6 | 2274.6 | 2096.1 | 1965.8 (224×64×224) | — (stays 2×) | no |

## 4. Drone Studio Full-Convergence Run & ETA Accuracy

- **Completed iterations:** 116 (converged: true)
- **Total solve wall time:** 18m 15s (1095099 ms)
- **Final compliance / volFrac / change:** 1.9323e-1 / 8.20% / 0.00113
- **Actual Fine/Coarse mean iteration time ratio:** **8.83×** (UI `estimateEtaMs` assumes `fineRatio = 8.00×`)

| Iter | Stage | Iter Time (ms) | EMA (ms) | UI `estimateEtaMs` | Actual Remaining | Est / Actual |
|---:|---|---:|---:|---:|---:|---:|
| 1 | coarse | 1229 | 1229 | 17m 11s | 18m 14s | 0.94× |
| 2 | coarse | 1061 | 1179 | 16m 28s | 18m 13s | 0.90× |
| 5 | coarse | 1201 | 1095 | 15m 15s | 18m 10s | 0.84× |
| 10 | coarse | 1374 | 1118 | 15m 28s | 18m 05s | 0.86× |
| 15 | coarse | 1610 | 1530 | 21m 02s | 17m 56s | 1.17× |
| 20 | coarse | 1957 | 1720 | 23m 30s | 17m 48s | 1.32× |
| 30 | coarse | 1863 | 1780 | 24m 02s | 17m 30s | 1.37× |
| 39 | coarse | 1412 | 1458 | 19m 28s | 17m 17s | 1.13× |
| 40 | coarse | 2470 | 1761 | 23m 29s | 17m 15s | 1.36× |
| 41 | fine | 26445 | 9166 | 15m 07s | 16m 48s | 0.90× |
| 42 | fine | 20289 | 12503 | 20m 25s | 16m 28s | 1.24× |
| 45 | fine | 19236 | 16750 | 26m 31s | 15m 31s | 1.71× |
| 50 | fine | 17911 | 15783 | 23m 40s | 14m 15s | 1.66× |
| 60 | fine | 23712 | 21717 | 28m 57s | 10m 53s | 2.66× |
| 80 | fine | 10653 | 10759 | 10m 46s | 6m 33s | 1.64× |
| 100 | fine | 11045 | 10063 | 6m 43s | 2m 26s | 2.75× |
| 116 | fine | 17946 | 9605 | 3m 51s | 0.0s | 1.00× |

## 5. Final State per Scenario

| Scenario | Steps | Total Loop Wall | Compliance | VolFrac | Change | Done / Converged |
|---|---:|---:|---:|---:|---:|---|
| droneFrame_studio_20 | 20 | 25.6s | 5.3968e-1 | 8.20% | 0.14978 | false / false |
| droneFrame_ultra_20 | 20 | 6.3s | 7.0514e-1 | 8.20% | 0.14983 | false / false |
| cantilever3d_studio_old_87x43x87_20 | 20 | 29.1s | 1.1316e-1 | 20.00% | 0.15000 | false / false |
| cantilever3d_studio_new_88x40x88_20 | 20 | 3.2s | 8.8592e-2 | 20.00% | 0.15000 | false / false |
| cantilever3d_studio_new_88x40x88_fine_20 | 20 | 26.7s | 1.1329e-1 | 20.00% | 0.15000 | false / false |
| aeroBracket_ultra_20 | 20 | 12.4s | 1.1924e-1 | 12.00% | 0.14996 | false / false |
| droneFrame_studio_full | 116 | 18m 15s | 1.9323e-1 | 8.20% | 0.00113 | true / true |
