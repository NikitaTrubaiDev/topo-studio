# TopoStudio 3D Solver Performance

- **Generated:** 2026-12-05T15:24:55.898Z
- **Git HEAD:** `77817fa`
- **CPU:** AMD Ryzen 9 8940HX with Radeon Graphics         (32 logical threads)
- **Node:** v26.13.1
- **Engine:** WASM SIMD128, exact 3D Implicit (Skeletal Bionic) worker path; threads `auto` (solver threads available: droneFrame_studio_full=8); mirrored load cases `off`
- **Rerun command:** `node perf/run.mjs --threads=auto --dedup=off`

## 0. Before / After (`baseline` → this run)

Before: `d2974ba` (2026-12-04T13:02:11.452Z), engine 1 thread.

| Scenario | Threads | Median Iter before (ms) | after (ms) | Speedup | Loop wall before | after | Speedup | Peak RSS before (MB) | after (MB) | Compliance before | after | Rel. Δ | VolFrac before / after | Steps before / after |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|---|
| droneFrame_studio_full [coarse] | 8 | 1601.1 | 468.5 | 3.42× | | | | 950 | 3843 | | | | | |
| droneFrame_studio_full [fine] | 8 | 12747.5 | 3630.8 | 3.51× | | | | 950 | 3843 | | | | | |
| droneFrame_studio_full | 8 | 9184.0 | 2519.4 | 3.65× | 18m 15s | 5m 14s | 3.49× | 950 | 3843 | 1.932251e-1 | 1.932251e-1 | 0.00e+0 | 8.200% / 8.200% | 116 / 116 |

"Median Iter" is the steady-state median per scenario (whole run). Speedups are before / after. Compliance and VolFrac are the final states of the run (20 iterations, or full convergence).

## 1. Scenario Summary (Medians across runs)

| Scenario | Active Grid (Elems) | LCs | Runs (CPU%) | Setup (ms) | Median Iter (ms) | Mean Iter (ms) | Prep % | Solve % | Sens % | Filter % | Update % | Stress % | Other % | PCG iters (med / max) | Peak RSS / WASM (MB) |
|---|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|---:|
| droneFrame_studio_full [coarse 1..40] | 56×16×56 (50,176) | 7 | 1 (10%) | 2079 | 468.5 | 486.6 | 15.9% | 69.0% | 1.1% | 0.6% | 0.8% | 12.6% | 0.0% | 9.0 / 15 | 3843 (Δ3636) / 395 |
| droneFrame_studio_full [fine 41..116] | 112×32×112 (401,408) | 7 | 1 (10%) | 3025 | 3630.8 | 3782.1 | 13.0% | 69.4% | 1.1% | 1.6% | 0.9% | 14.0% | 0.0% | 6.0 / 17 | 3843 (Δ3636) / 395 |

## 2. Setup Breakdown & Multigrid Hierarchy

| Scenario | WASM init (ms) | Preset/Voxel (ms) | Solver ctor (ms) | 1st-step MG build (ms) | Fine Transition + MG (ms) | Browser Preview Fine Simp3D (ms) | MG Levels / Coarsest DOFs / Galerkin |
|---|---:|---:|---:|---:|---:|---:|---|
| droneFrame_studio_full | 0.9 | 12.0 | 2028.6 | 37.9 | 2867 + 158 | 2887.4 | 56x16x56: L=3, coarseDOF=3375, gal=true; 112x32x112: L=4, coarseDOF=3375, gal=true |

## 3. Stress-Overlay Timings

| Scenario | Active Grid | `calculateStress` (ms) | `stressSummary` (ms) | Solver Stress Total (ms) | Implicit SDF Cold (ms) | Implicit SDF Warm +Stress 2× (ms) | Implicit SDF Final +Stress (ms) | UI Drops Coarse Stress? |
|---|---|---:|---:|---:|---:|---:|---:|---|
| droneFrame_studio_full | 112×32×112 (fine) | 2334.6 | 7.0 | 2341.7 | 2125.4 | 1990.3 (224×64×224) | — (stays 2×) | no |

## 4. Drone Studio Full-Convergence Run & ETA Accuracy

- **Completed iterations:** 116 (converged: true)
- **Total solve wall time:** 5m 14s (313616 ms)
- **Final compliance / volFrac / change:** 1.9323e-1 / 8.20% / 0.00113
- **Actual Fine/Coarse mean iteration time ratio:** **7.77×** (UI `estimateEtaMs` assumes `fineRatio = 8.00×`)

| Iter | Stage | Iter Time (ms) | EMA (ms) | UI `estimateEtaMs` | Actual Remaining | Est / Actual |
|---:|---|---:|---:|---:|---:|---:|
| 1 | coarse | 1202 | 1202 | 16m 49s | 5m 12s | 3.23× |
| 2 | coarse | 339 | 943 | 13m 11s | 5m 12s | 2.53× |
| 5 | coarse | 597 | 608 | 8m 27s | 5m 11s | 1.63× |
| 10 | coarse | 613 | 447 | 6m 11s | 5m 09s | 1.20× |
| 15 | coarse | 678 | 528 | 7m 15s | 5m 07s | 1.42× |
| 20 | coarse | 789 | 571 | 7m 49s | 5m 04s | 1.54× |
| 30 | coarse | 758 | 585 | 7m 54s | 4m 58s | 1.59× |
| 39 | coarse | 407 | 439 | 5m 52s | 4m 54s | 1.20× |
| 40 | coarse | 912 | 581 | 7m 45s | 4m 53s | 1.58× |
| 41 | fine | 9779 | 3340 | 5m 31s | 4m 44s | 1.17× |
| 42 | fine | 5583 | 4013 | 6m 33s | 4m 38s | 1.41× |
| 45 | fine | 7330 | 5397 | 8m 33s | 4m 21s | 1.97× |
| 50 | fine | 7705 | 5371 | 8m 03s | 3m 56s | 2.05× |
| 60 | fine | 6138 | 4729 | 6m 18s | 3m 10s | 1.99× |
| 80 | fine | 5168 | 3964 | 3m 58s | 1m 51s | 2.15× |
| 100 | fine | 4818 | 3347 | 2m 14s | 50.4s | 2.66× |
| 116 | fine | 7329 | 4057 | 1m 37s | 0.0s | 1.00× |

## 5. Final State per Scenario

| Scenario | Steps | Total Loop Wall | Compliance | VolFrac | Change | Done / Converged |
|---|---:|---:|---:|---:|---:|---|
| droneFrame_studio_full | 116 | 5m 14s | 1.9323e-1 | 8.20% | 0.00113 | true / true |
