# TopoStudio 3D Solver Performance

- **Generated:** 2026-12-05T15:33:25.064Z
- **Git HEAD:** `77817fa`
- **CPU:** AMD Ryzen 9 8940HX with Radeon Graphics         (32 logical threads)
- **Node:** v26.13.1
- **Engine:** WASM SIMD128, exact 3D Implicit (Skeletal Bionic) worker path; threads `auto` (solver threads available: droneFrame_studio_20=8, droneFrame_ultra_20=8, cantilever3d_studio_old_87x43x87_20=8, cantilever3d_studio_new_88x40x88_20=8, cantilever3d_studio_new_88x40x88_fine_20=8, aeroBracket_ultra_20=8, droneFrame_studio_full=8); mirrored load cases `on`
- **Rerun command:** `node perf/run.mjs --threads=auto --dedup=on`

## 0. Before / After (`baseline` → this run)

Before: `d2974ba` (2026-12-04T13:02:11.452Z), engine 1 thread.

| Scenario | Threads | Median Iter before (ms) | after (ms) | Speedup | Loop wall before | after | Speedup | Peak RSS before (MB) | after (MB) | Compliance before | after | Rel. Δ | VolFrac before / after | Steps before / after |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|---|
| droneFrame_studio_20 | 8 | 1338.2 | 361.7 | 3.70× | 25.6s | 7.9s | 3.22× | 668 | 836 | 5.396785e-1 | 5.396793e-1 | 1.46e-6 | 8.200% / 8.200% | 20 / 20 |
| droneFrame_ultra_20 | 8 | 328.4 | 82.2 | 3.99× | 6.3s | 2.1s | 3.06× | 389 | 504 | 7.051390e-1 | 7.051381e-1 | -1.23e-6 | 8.200% / 8.200% | 20 / 20 |
| cantilever3d_studio_old_87x43x87_20 | 8 | 1363.0 | 1276.2 | 1.07× | 29.1s | 27.4s | 1.06× | 702 | 751 | 1.131552e-1 | 1.131552e-1 | 0.00e+0 | 20.000% / 20.000% | 20 / 20 |
| cantilever3d_studio_new_88x40x88_20 | 8 | 143.2 | 135.5 | 1.06× | 3.2s | 3.0s | 1.04× | 308 | 354 | 8.859238e-2 | 8.859238e-2 | 0.00e+0 | 20.000% / 20.000% | 20 / 20 |
| cantilever3d_studio_new_88x40x88_fine_20 | 8 | 1234.5 | 1153.4 | 1.07× | 26.7s | 25.3s | 1.05× | 661 | 707 | 1.132922e-1 | 1.132922e-1 | 0.00e+0 | 20.000% / 20.000% | 20 / 20 |
| aeroBracket_ultra_20 | 8 | 614.7 | 193.4 | 3.18× | 12.4s | 4.4s | 2.84× | 442 | 582 | 1.192386e-1 | 1.192385e-1 | -3.37e-7 | 12.000% / 12.000% | 20 / 20 |
| droneFrame_studio_full [coarse] | 8 | 1601.1 | 374.7 | 4.27× | | | | 950 | 2448 | | | | | |
| droneFrame_studio_full [fine] | 8 | 12747.5 | 2702.5 | 4.72× | | | | 950 | 2448 | | | | | |
| droneFrame_studio_full | 8 | 9184.0 | 1856.8 | 4.95× | 18m 15s | 4m 02s | 4.53× | 950 | 2448 | 1.932251e-1 | 1.932237e-1 | -6.86e-6 | 8.200% / 8.200% | 116 / 116 |

"Median Iter" is the steady-state median per scenario (whole run). Speedups are before / after. Compliance and VolFrac are the final states of the run (20 iterations, or full convergence).

## 1. Scenario Summary (Medians across runs)

| Scenario | Active Grid (Elems) | LCs | Runs (CPU%) | Setup (ms) | Median Iter (ms) | Mean Iter (ms) | Prep % | Solve % | Sens % | Filter % | Update % | Stress % | Other % | PCG iters (med / max) | Peak RSS / WASM (MB) |
|---|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|---:|
| droneFrame_studio_20 | 56×16×56 (50,176) | 7 | 2 (1%,0%) | 2046 | 361.7 | 370.8 | 17.4% | 62.5% | 1.7% | 0.7% | 0.8% | 16.8% | 0.0% | 7.0 / 12 | 836 (Δ631) / 65 |
| droneFrame_ultra_20 | 36×12×36 (15,552) | 7 | 2 (2%,1%) | 795 | 82.2 | 96.0 | 15.1% | 60.1% | 2.4% | 0.7% | 0.9% | 20.6% | 0.1% | 7.5 / 11 | 504 (Δ305) / 21 |
| cantilever3d_studio_old_87x43x87_20 | 87×43×87 (325,467) | 1 | 2 (5%,2%) | 274 | 1276.2 | 1370.6 | 13.1% | 69.2% | 0.7% | 5.7% | 4.0% | 7.3% | 0.0% | 4.0 / 7 | 751 (Δ538) / 316 |
| cantilever3d_studio_new_88x40x88_20 | 44×20×44 (38,720) | 1 | 2 (9%,5%) | 140 | 135.5 | 147.4 | 35.3% | 49.9% | 0.8% | 1.8% | 3.9% | 8.3% | 0.1% | 3.0 / 4 | 354 (Δ150) / 53 |
| cantilever3d_studio_new_88x40x88_fine_20 | 88×40×88 (309,760) | 1 | 2 (19%,2%) | 260 | 1153.4 | 1256.2 | 23.5% | 59.5% | 0.7% | 4.4% | 4.1% | 7.8% | 0.0% | 3.0 / 5 | 707 (Δ502) / 304 |
| aeroBracket_ultra_20 | 36×24×24 (20,736) | 6 | 2 (7%,4%) | 1684 | 193.4 | 208.4 | 10.7% | 74.6% | 1.3% | 0.5% | 0.7% | 12.1% | 0.0% | 13.0 / 17 | 582 (Δ377) / 28 |
| droneFrame_studio_full [coarse 1..40] | 56×16×56 (50,176) | 7 | 1 (0%) | 1991 | 374.7 | 400.7 | 15.5% | 66.3% | 1.6% | 0.7% | 1.0% | 14.9% | 0.0% | 9.0 / 15 | 2448 (Δ2232) / 395 |
| droneFrame_studio_full [fine 41..116] | 112×32×112 (401,408) | 7 | 1 (0%) | 2936 | 2702.5 | 2895.4 | 11.8% | 66.2% | 1.9% | 2.0% | 1.2% | 17.0% | 0.0% | 6.5 / 17 | 2448 (Δ2232) / 395 |

## 2. Setup Breakdown & Multigrid Hierarchy

| Scenario | WASM init (ms) | Preset/Voxel (ms) | Solver ctor (ms) | 1st-step MG build (ms) | Fine Transition + MG (ms) | Browser Preview Fine Simp3D (ms) | MG Levels / Coarsest DOFs / Galerkin |
|---|---:|---:|---:|---:|---:|---:|---|
| droneFrame_studio_20 | 1.2 | 11.0 | 1996.0 | 37.8 | — | 2734.5 | 56x16x56: L=3, coarseDOF=3375, gal=true |
| droneFrame_ultra_20 | 1.0 | 5.9 | 766.8 | 20.8 | — | 911.4 | 36x12x36: L=3, coarseDOF=1200, gal=true |
| cantilever3d_studio_old_87x43x87_20 | 0.9 | 4.0 | 115.0 | 153.5 | — | — | 87x43x87: L=4, coarseDOF=2178, gal=false |
| cantilever3d_studio_new_88x40x88_20 | 0.9 | 4.2 | 101.0 | 34.0 | — | — | 44x20x44: L=3, coarseDOF=2592, gal=true |
| cantilever3d_studio_new_88x40x88_fine_20 | 3.3 | 4.2 | 104.8 | 147.4 | — | — | 88x40x88: L=4, coarseDOF=2592, gal=true |
| aeroBracket_ultra_20 | 0.9 | 8.8 | 1649.9 | 24.8 | — | 1785.2 | 36x24x24: L=3, coarseDOF=1470, gal=true |
| droneFrame_studio_full | 1.3 | 10.9 | 1942.1 | 37.1 | 2782 + 153 | 2785.3 | 56x16x56: L=3, coarseDOF=3375, gal=true; 112x32x112: L=4, coarseDOF=3375, gal=true |

## 3. Stress-Overlay Timings

| Scenario | Active Grid | `calculateStress` (ms) | `stressSummary` (ms) | Solver Stress Total (ms) | Implicit SDF Cold (ms) | Implicit SDF Warm +Stress 2× (ms) | Implicit SDF Final +Stress (ms) | UI Drops Coarse Stress? |
|---|---|---:|---:|---:|---:|---:|---:|---|
| droneFrame_studio_20 | 56×16×56 (coarse) | 287.6 | 1.2 | 288.8 | 1941.1 | 1736.1 (224×64×224) | — (stays 2×) | YES |
| droneFrame_ultra_20 | 36×12×36 (coarse) | 93.3 | 0.4 | 93.6 | 678.5 | 679.6 (144×48×144) | 1237.9 (216×72×216) | YES |
| cantilever3d_studio_old_87x43x87_20 | 87×43×87 (fine) | 505.0 | 14.2 | 519.2 | 1491.5 | 1292.4 (174×86×174) | — (stays 2×) | no |
| cantilever3d_studio_new_88x40x88_20 | 44×20×44 (coarse) | 76.2 | 1.5 | 77.6 | 1215.9 | 1467.1 (176×80×176) | — (stays 2×) | YES |
| cantilever3d_studio_new_88x40x88_fine_20 | 88×40×88 (fine) | 599.4 | 14.7 | 614.1 | 1302.5 | 1357.4 (176×80×176) | — (stays 2×) | no |
| aeroBracket_ultra_20 | 36×24×24 (coarse) | 118.2 | 0.5 | 118.7 | 943.3 | 858.6 (144×96×96) | 1675.4 (216×144×144) | YES |
| droneFrame_studio_full | 112×32×112 (fine) | 2208.8 | 6.8 | 2215.6 | 2030.5 | 1868.3 (224×64×224) | — (stays 2×) | no |

## 4. Drone Studio Full-Convergence Run & ETA Accuracy

- **Completed iterations:** 116 (converged: true)
- **Total solve wall time:** 4m 02s (241916 ms)
- **Final compliance / volFrac / change:** 1.9322e-1 / 8.20% / 0.00113
- **Actual Fine/Coarse mean iteration time ratio:** **7.23×** (UI `estimateEtaMs` assumes `fineRatio = 8.00×`)

| Iter | Stage | Iter Time (ms) | EMA (ms) | UI `estimateEtaMs` | Actual Remaining | Est / Actual |
|---:|---|---:|---:|---:|---:|---:|
| 1 | coarse | 846 | 846 | 11m 50s | 4m 01s | 2.94× |
| 2 | coarse | 273 | 674 | 9m 25s | 4m 01s | 2.35× |
| 5 | coarse | 523 | 472 | 6m 34s | 3m 60s | 1.64× |
| 10 | coarse | 543 | 379 | 5m 15s | 3m 58s | 1.32× |
| 15 | coarse | 600 | 446 | 6m 08s | 3m 56s | 1.56× |
| 20 | coarse | 661 | 466 | 6m 22s | 3m 54s | 1.63× |
| 30 | coarse | 652 | 490 | 6m 37s | 3m 50s | 1.73× |
| 39 | coarse | 330 | 355 | 4m 44s | 3m 46s | 1.26× |
| 40 | coarse | 777 | 482 | 6m 25s | 3m 45s | 1.71× |
| 41 | fine | 8291 | 2824 | 4m 40s | 3m 37s | 1.29× |
| 42 | fine | 4137 | 3218 | 5m 15s | 3m 33s | 1.48× |
| 45 | fine | 5912 | 4239 | 6m 43s | 3m 19s | 2.02× |
| 50 | fine | 6389 | 4239 | 6m 22s | 3m 01s | 2.11× |
| 60 | fine | 4958 | 3650 | 4m 52s | 2m 25s | 2.01× |
| 80 | fine | 4278 | 3040 | 3m 02s | 1m 26s | 2.13× |
| 100 | fine | 4042 | 2647 | 1m 46s | 39.6s | 2.67× |
| 116 | fine | 6192 | 3365 | 1m 21s | 0.0s | 1.00× |

## 5. Final State per Scenario

| Scenario | Steps | Total Loop Wall | Compliance | VolFrac | Change | Done / Converged |
|---|---:|---:|---:|---:|---:|---|
| droneFrame_studio_20 | 20 | 7.9s | 5.3968e-1 | 8.20% | 0.14978 | false / false |
| droneFrame_ultra_20 | 20 | 2.1s | 7.0514e-1 | 8.20% | 0.14983 | false / false |
| cantilever3d_studio_old_87x43x87_20 | 20 | 27.4s | 1.1316e-1 | 20.00% | 0.15000 | false / false |
| cantilever3d_studio_new_88x40x88_20 | 20 | 3.0s | 8.8592e-2 | 20.00% | 0.15000 | false / false |
| cantilever3d_studio_new_88x40x88_fine_20 | 20 | 25.3s | 1.1329e-1 | 20.00% | 0.15000 | false / false |
| aeroBracket_ultra_20 | 20 | 4.4s | 1.1924e-1 | 12.00% | 0.14996 | false / false |
| droneFrame_studio_full | 116 | 4m 02s | 1.9322e-1 | 8.20% | 0.00113 | true / true |

## 6. Mirrored Load-Case Dedup: On vs Off (Phase 18.6b)

Separate single runs of `droneFrame_studio_full`, 8 solver threads (`node perf/run.mjs --scenarios=droneFrame_studio_full --dedup=off|on --name=phase18_6b_drone_dedup_off|on`; full reports in `phase18_6b_drone_dedup_off.*` / `phase18_6b_drone_dedup_on.*`).

| Dedup | Solves / iteration | Total wall | Peak RSS (MB) | Final compliance | VolFrac | Change | Iterations |
|---|---:|---:|---:|---:|---:|---:|---:|
| baseline (1 thread, no dedup) | 7 | 18m 15s | 950 | 0.19322506096227252 | 0.08199999999091832 | 0.0011347855867362977 | 116 |
| off (parallel) | 7 | 5m 14s | 3843 | 0.19322506096227252 (bit-identical) | 0.08199999999091832 | 0.0011347855867362977 | 116 |
| on (parallel) | 4 | 4m 08s (4m 02s in the suite run) | 2448 | 0.1932237345 (−6.86e-6 rel.) | 0.08199999998900 | 0.0011342879 | 116 |

Drone pairs: reversed hover → hover, pitch → roll, side-z → side-x (x↔z diagonal swap); landing is self-symmetric. Drone Ultra full convergence on vs off: both 100 iterations, compliance +9.85e-7 rel., density L∞ 3.9e-4 (mean |Δ| 1.6e-7), 0 elements crossing 0.5 out of 124,416; 86.6 s → 67.8 s. The remaining fine-stage time is dominated by full-frame `calculateStress` (~2.3 s every 5th iteration), which is Phase 18.6c scope.
