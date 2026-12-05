# TopoStudio 3D Solver Performance

- **Generated:** 2026-12-05T15:19:05.271Z
- **Git HEAD:** `77817fa`
- **CPU:** AMD Ryzen 9 8940HX with Radeon Graphics         (32 logical threads)
- **Node:** v26.13.1
- **Engine:** WASM SIMD128, exact 3D Implicit (Skeletal Bionic) worker path; threads `auto` (solver threads available: droneFrame_studio_full=8); mirrored load cases `on`
- **Rerun command:** `node perf/run.mjs --threads=auto --dedup=on`

## 0. Before / After (`baseline` → this run)

Before: `d2974ba` (2026-12-04T13:02:11.452Z), engine 1 thread.

| Scenario | Threads | Median Iter before (ms) | after (ms) | Speedup | Loop wall before | after | Speedup | Peak RSS before (MB) | after (MB) | Compliance before | after | Rel. Δ | VolFrac before / after | Steps before / after |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|---|
| droneFrame_studio_full [coarse] | 8 | 1601.1 | 381.7 | 4.19× | | | | 950 | 2443 | | | | | |
| droneFrame_studio_full [fine] | 8 | 12747.5 | 2760.9 | 4.62× | | | | 950 | 2443 | | | | | |
| droneFrame_studio_full | 8 | 9184.0 | 1904.4 | 4.82× | 18m 15s | 4m 08s | 4.41× | 950 | 2443 | 1.932251e-1 | 1.932237e-1 | -6.86e-6 | 8.200% / 8.200% | 116 / 116 |

"Median Iter" is the steady-state median per scenario (whole run). Speedups are before / after. Compliance and VolFrac are the final states of the run (20 iterations, or full convergence).

## 1. Scenario Summary (Medians across runs)

| Scenario | Active Grid (Elems) | LCs | Runs (CPU%) | Setup (ms) | Median Iter (ms) | Mean Iter (ms) | Prep % | Solve % | Sens % | Filter % | Update % | Stress % | Other % | PCG iters (med / max) | Peak RSS / WASM (MB) |
|---|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|---:|
| droneFrame_studio_full [coarse 1..40] | 56×16×56 (50,176) | 7 | 1 (10%) | 2067 | 381.7 | 402.9 | 15.8% | 65.8% | 1.6% | 0.7% | 1.0% | 15.1% | 0.0% | 9.0 / 15 | 2443 (Δ2236) / 395 |
| droneFrame_studio_full [fine 41..116] | 112×32×112 (401,408) | 7 | 1 (10%) | 3041 | 2760.9 | 2981.3 | 12.1% | 65.4% | 1.9% | 2.0% | 1.2% | 17.3% | 0.0% | 6.5 / 17 | 2443 (Δ2236) / 395 |

## 2. Setup Breakdown & Multigrid Hierarchy

| Scenario | WASM init (ms) | Preset/Voxel (ms) | Solver ctor (ms) | 1st-step MG build (ms) | Fine Transition + MG (ms) | Browser Preview Fine Simp3D (ms) | MG Levels / Coarsest DOFs / Galerkin |
|---|---:|---:|---:|---:|---:|---:|---|
| droneFrame_studio_full | 1.0 | 11.7 | 2016.5 | 37.6 | 2887 + 154 | 2932.2 | 56x16x56: L=3, coarseDOF=3375, gal=true; 112x32x112: L=4, coarseDOF=3375, gal=true |

## 3. Stress-Overlay Timings

| Scenario | Active Grid | `calculateStress` (ms) | `stressSummary` (ms) | Solver Stress Total (ms) | Implicit SDF Cold (ms) | Implicit SDF Warm +Stress 2× (ms) | Implicit SDF Final +Stress (ms) | UI Drops Coarse Stress? |
|---|---|---:|---:|---:|---:|---:|---:|---|
| droneFrame_studio_full | 112×32×112 (fine) | 2294.4 | 6.9 | 2301.3 | 2063.3 | 1945.4 (224×64×224) | — (stays 2×) | no |

## 4. Drone Studio Full-Convergence Run & ETA Accuracy

- **Completed iterations:** 116 (converged: true)
- **Total solve wall time:** 4m 08s (248425 ms)
- **Final compliance / volFrac / change:** 1.9322e-1 / 8.20% / 0.00113
- **Actual Fine/Coarse mean iteration time ratio:** **7.40×** (UI `estimateEtaMs` assumes `fineRatio = 8.00×`)

| Iter | Stage | Iter Time (ms) | EMA (ms) | UI `estimateEtaMs` | Actual Remaining | Est / Actual |
|---:|---|---:|---:|---:|---:|---:|
| 1 | coarse | 931 | 931 | 13m 01s | 4m 07s | 3.15× |
| 2 | coarse | 260 | 729 | 10m 11s | 4m 07s | 2.47× |
| 5 | coarse | 524 | 491 | 6m 50s | 4m 06s | 1.66× |
| 10 | coarse | 542 | 379 | 5m 14s | 4m 05s | 1.28× |
| 15 | coarse | 602 | 446 | 6m 08s | 4m 03s | 1.52× |
| 20 | coarse | 661 | 468 | 6m 24s | 4m 00s | 1.59× |
| 30 | coarse | 668 | 496 | 6m 42s | 3m 56s | 1.70× |
| 39 | coarse | 333 | 361 | 4m 49s | 3m 53s | 1.24× |
| 40 | coarse | 789 | 489 | 6m 31s | 3m 52s | 1.69× |
| 41 | fine | 8181 | 2797 | 4m 37s | 3m 44s | 1.24× |
| 42 | fine | 4180 | 3212 | 5m 15s | 3m 39s | 1.43× |
| 45 | fine | 6043 | 4298 | 6m 48s | 3m 26s | 1.99× |
| 50 | fine | 6618 | 4336 | 6m 30s | 3m 07s | 2.09× |
| 60 | fine | 5194 | 3778 | 5m 02s | 2m 30s | 2.01× |
| 80 | fine | 4367 | 3097 | 3m 06s | 1m 29s | 2.09× |
| 100 | fine | 4228 | 2780 | 1m 51s | 41.1s | 2.71× |
| 116 | fine | 6242 | 3450 | 1m 23s | 0.0s | 1.00× |

## 5. Final State per Scenario

| Scenario | Steps | Total Loop Wall | Compliance | VolFrac | Change | Done / Converged |
|---|---:|---:|---:|---:|---:|---|
| droneFrame_studio_full | 116 | 4m 08s | 1.9322e-1 | 8.20% | 0.00113 | true / true |
