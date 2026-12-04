# TopoStudio 3D Performance Harness

Reproducible headless Node benchmark harness for the 3D WASM SIMD128 solver (`SequencedSimp3D` / `Simp3D` / `DensityFilter3D` / `Analysis3D` / `implicitSdf`), matching the exact 3D Implicit (Skeletal Bionic) browser worker configuration.

## Rerun Command

From the repository root (`C:\Users\G614PR\Desktop\TopoStudio`):

```bash
node perf/run.mjs
```

On Windows PowerShell without `node` on default `PATH`:

```powershell
cmd /c "set PATH=C:\Program Files\nodejs;C:\Users\G614PR\.cargo\bin;%PATH% && node perf/run.mjs"
```

### CLI Options

- `--scenarios=id1,id2` — run only listed scenarios (see `perf/scenarios.ts`)
- `--runs=N` — override repetition count per scenario (default: 2 for 20-iter scenarios, 1 for full-convergence Drone Studio)
- `--skip-full` — skip the full-convergence Drone Studio run

## Scenarios

| ID | Description |
|---|---|
| `droneFrame_studio_20` | Drone Frame natural size (220×64×220 mm), Studio `112×32×112` (401k), sequencing `56×16×56`, 7 load cases, 20 iters |
| `droneFrame_ultra_20` | Drone Frame natural size, Ultra `72×24×72` (124k), sequencing `36×12×36`, 7 load cases, 20 iters |
| `cantilever3d_studio_old_87x43x87_20` | Cantilever resized `120×60×120 mm`, old Studio grid `87×43×87` (325k, no sequencing, non-nested MG), 1 load case, 20 iters |
| `cantilever3d_studio_new_88x40x88_20` | Cantilever resized `120×60×120 mm`, Phase-18.5 grid `88×40×88` (310k, sequencing `44×20×44`, nested MG), 1 load case, 20 iters |
| `cantilever3d_studio_new_88x40x88_fine_20` | Same `88×40×88` grid without sequencing (direct fine-grid comparison vs `87×43×87`), 20 iters |
| `aeroBracket_ultra_20` | Aero Bracket natural size (140×96×92 mm), Ultra `72×48×48` (166k), sequencing `36×24×24`, 6 load cases, 20 iters |
| `droneFrame_studio_full` | Full convergence run of Drone Frame Studio (`112×32×112`, seq `56×16×56` → `112×32×112`, up to 140 iters) + ETA trace |

## Methodology

- **Zero product-code edits:** `perf/instrument.ts` wraps `WasmBackend3D`, `WasmSolver3D`, `DensityFilter3D`, `Analysis3D`, `Simp3D`, and `SequencedSimp3D` prototypes at runtime only.
- **Process isolation:** Each run executes in a fresh child Node process so `process.memoryUsage().rss` and WASM linear memory are isolated per scenario.
- **CPU hygiene:** Before every run, the harness checks Windows CPU load (< 20%) and ensures no other `vitest` process is running, waiting in 60 s intervals if busy, and records starting CPU load %.
- **Outputs:**
  - `perf/results/baseline.json` — full machine-readable timings, per-iteration breakdowns, PCG iteration arrays, memory, stress-overlay timings, and ETA trace.
  - `perf/results/baseline.md` — summary tables for human review.
