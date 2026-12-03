import { defaultParams3D, presetSize3D, resolvePresetGrid3D } from '../../solver3d/presets3d'
import { elementCount, type Grid3D } from '../../solver3d/types3d'
import { appVersion } from '../../version'
import { projectFormat3D, projectSchemaVersion3D, type Project3D, type Solved3D } from '../project3d'

export const fixtureGrid: Grid3D = { nelx: 6, nely: 4, nelz: 4, widthMm: 60, heightMm: 40, depthMm: 40 }
export const fixtureSurface = {
  vertices: Float64Array.of(0, 0, 0, 10, 0, 0, 0, 10, 0, 0, 0, 10),
  triangles: Uint32Array.of(0, 2, 1, 0, 1, 3, 0, 3, 2, 1, 2, 3),
  brepFaces: Int32Array.of(-1, 0, 1, 2),
}
export function fixtureRun(size: number): Solved3D {
  const density = new Float64Array(size).fill(0.5)
  const vonMises = new Float64Array(size).fill(12)
  return {
    frame: { iteration: 5, done: false, compliance: 423, volFrac: 0.5, change: 0.04, maxVonMises: 12, p95VonMises: 12,
      metrics: { initialMass: 1200, mass: 600, saved: 50, maxDeflection: 0.32, interiorMaxVonMises: 8,
        safetyFactor: 5, interiorSafetyFactor: 6 }, density, vonMises },
    state: 'paused', samples: [{ iteration: 1, compliance: 450, volFrac: 0.6 }, { iteration: 5, compliance: 423, volFrac: 0.5 }],
    verification: { threshold: 0.54, result: { density: new Float64Array(size).fill(1), vonMises,
      disconnectedRemoved: 2, unstableRemoved: 0, compliance: 365, maxDeflection: 0.17, relativeResidual: 1e-8,
      iterations: 33, maxVonMises: 12, p95VonMises: 12, interiorMaxVonMises: 8, peakNearBoundary: true,
      safetyFactor: 5, p95SafetyFactor: 5, interiorSafetyFactor: 6, engine: 'js', solidFraction: 0.53, mass: 640 } },
  }
}

export function projectFixture(cad = false): Project3D {
  const size = presetSize3D('cantilever3d')
  const grid = cad ? fixtureGrid : resolvePresetGrid3D('cantilever3d', 0, false, size).grid
  const n = elementCount(grid)
  return {
    format: projectFormat3D, schemaVersion: projectSchemaVersion3D, appVersion, savedAt: '2026-12-03T10:10:00.000Z',
    mode: 'fem3d', title: cad ? 'part.step' : 'cantilever3d',
    model: cad ? { kind: 'cad', grid, origin: [-1, 0, 2], passiveVoid: new Uint8Array(n),
      source: { name: 'part.step', mesh: fixtureSurface }, mask: { mode: 'outside', source: { name: 'mask.stl', mesh: fixtureSurface } } }
      : { kind: 'preset', preset: 'cantilever3d', size },
    mesh: { elementType: 'hex8', resolution: 0 }, material: 'steel', params: { ...defaultParams3D },
    controls: { rminManual: false, branching: { enabled: false, strength: 0.5 }, stressLimit: { enabled: false } },
    view: { mode: 'auto', sections: [1, 1, 0.75], smoothing: 4, threshold: 0.5, renderQuality: 'auto' }, solved: fixtureRun(n),
  }
}
