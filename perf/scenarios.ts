import { materials } from '../src/solver/presets'
import {
  defaultParams3D,
  isEngineeringPreset3D,
  makePreset3D,
  presetSize3D,
  presetSymmetry3D,
  presetVolumeFraction3D,
  skeletalFilterRadius3D,
  skeletalParams3D,
  type Preset3D,
} from '../src/solver3d/presets3d'
import type { Grid3D, SimpParams3D, SimpProblem3D } from '../src/solver3d/types3d'

export interface ScenarioSpec {
  id: string
  label: string
  preset: Preset3D
  grid: Grid3D
  sequencing?: { coarseGrid: [number, number, number]; iterations: number }
  maxSteps: number
  runs: number
  /** Wall-clock cutoff in ms (used for full-convergence run). */
  maxWallMs?: number
  /** Whether to also measure fine-grid stress overlay directly (in addition to active stage). */
  measureFineStressOverlay?: boolean
}

export const SCENARIOS: ScenarioSpec[] = [
  {
    id: 'droneFrame_studio_20',
    label: 'Drone Frame Studio (112x32x112, seq 56x16x56, 7 LC) - 20 iters',
    preset: 'droneFrame',
    grid: { ...presetSize3D('droneFrame'), nelx: 112, nely: 32, nelz: 112 },
    sequencing: { coarseGrid: [56, 16, 56], iterations: 40 },
    maxSteps: 20,
    runs: 2,
  },
  {
    id: 'droneFrame_ultra_20',
    label: 'Drone Frame Ultra (72x24x72, seq 36x12x36, 7 LC) - 20 iters',
    preset: 'droneFrame',
    grid: { ...presetSize3D('droneFrame'), nelx: 72, nely: 24, nelz: 72 },
    sequencing: { coarseGrid: [36, 12, 36], iterations: 40 },
    maxSteps: 20,
    runs: 2,
  },
  {
    id: 'cantilever3d_studio_old_87x43x87_20',
    label: 'Cantilever 120x60x120 Studio OLD (87x43x87, no seq, non-nested MG, 1 LC) - 20 iters',
    preset: 'cantilever3d',
    grid: { widthMm: 120, heightMm: 60, depthMm: 120, nelx: 87, nely: 43, nelz: 87 },
    sequencing: undefined,
    maxSteps: 20,
    runs: 2,
  },
  {
    id: 'cantilever3d_studio_new_88x40x88_20',
    label: 'Cantilever 120x60x120 Studio NEW (88x40x88, seq 44x20x44, nested MG, 1 LC) - 20 iters',
    preset: 'cantilever3d',
    grid: { widthMm: 120, heightMm: 60, depthMm: 120, nelx: 88, nely: 40, nelz: 88 },
    sequencing: { coarseGrid: [44, 20, 44], iterations: 40 },
    maxSteps: 20,
    runs: 2,
  },
  {
    id: 'cantilever3d_studio_new_88x40x88_fine_20',
    label: 'Cantilever 120x60x120 Studio NEW fine-only (88x40x88, no seq, nested MG, 1 LC) - 20 iters',
    preset: 'cantilever3d',
    grid: { widthMm: 120, heightMm: 60, depthMm: 120, nelx: 88, nely: 40, nelz: 88 },
    sequencing: undefined,
    maxSteps: 20,
    runs: 2,
  },
  {
    id: 'aeroBracket_ultra_20',
    label: 'Aero Bracket Ultra (72x48x48, seq 36x24x24, 6 LC) - 20 iters',
    preset: 'aeroBracket',
    grid: { ...presetSize3D('aeroBracket'), nelx: 72, nely: 48, nelz: 48 },
    sequencing: { coarseGrid: [36, 24, 24], iterations: 40 },
    maxSteps: 20,
    runs: 2,
  },
  {
    id: 'droneFrame_studio_full',
    label: 'Drone Frame Studio FULL convergence (112x32x112, seq 56x16x56->112x32x112, 7 LC)',
    preset: 'droneFrame',
    grid: { ...presetSize3D('droneFrame'), nelx: 112, nely: 32, nelz: 112 },
    sequencing: { coarseGrid: [56, 16, 56], iterations: 40 },
    maxSteps: 140,
    runs: 1,
    maxWallMs: 19 * 60 * 1000,
    measureFineStressOverlay: true,
  },
]

/** Build the exact SimpProblem3D that Workbench3D builds in 3D Implicit (Skeletal Bionic) mode. */
export function buildScenarioProblem(spec: ScenarioSpec): SimpProblem3D {
  const engineering = isEngineeringPreset3D(spec.preset)
  const params: SimpParams3D = {
    ...defaultParams3D,
    ...skeletalParams3D,
    volFrac: presetVolumeFraction3D(spec.preset, true),
    symmetry: presetSymmetry3D(spec.preset, true),
    preserveBoundaryMaterial: !engineering,
    rmin: skeletalFilterRadius3D(spec.grid),
    ...(spec.sequencing ? { sequencing: spec.sequencing } : {}),
  }
  return makePreset3D(spec.preset, spec.grid, params, materials.steel, 'hex8')
}
