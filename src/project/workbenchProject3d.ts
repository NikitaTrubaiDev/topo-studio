import type { Verification3D } from '../components/Engineering'
import type { TimedSnapshot3D } from '../workers/protocol3d'
import { appVersion } from '../version'
import { projectFormat3D, projectSchemaVersion3D, type Project3D, type Solved3D } from './project3d'

type ProjectSettings = Omit<Project3D, 'format' | 'schemaVersion' | 'appVersion' | 'savedAt' | 'solved'>
type RunSnapshot = {
  state: string
  frame?: TimedSnapshot3D
  stressFrame?: TimedSnapshot3D
  samples: Solved3D['samples']
  solver?: Solved3D['solver']
  refinedMesh?: Solved3D['refinedMesh']
  runStressMPa?: number
  verification?: Verification3D
}

export function buildProject3D(settings: ProjectSettings, run: RunSnapshot, now = new Date()): Project3D {
  const project: Project3D = { format: projectFormat3D, schemaVersion: projectSchemaVersion3D,
    savedAt: now.toISOString(), appVersion, ...settings }
  const { frame, stressFrame, state, samples, solver, refinedMesh, runStressMPa, verification } = run
  if (frame && frame.stage !== 'coarse' && (state === 'paused' || state === 'complete')) {
    const { displacements: _u, iterMs: _ms, grid: _grid, ...result } = frame
    const stress = stressFrame?.iteration === frame.iteration && stressFrame.vonMises.length === frame.density.length
      ? stressFrame : undefined
    project.solved = {
      frame: { ...result, stage: frame.stage,
        vonMises: stress?.vonMises ?? (frame.vonMises.length === frame.density.length ? frame.vonMises : new Float64Array(0)) },
      state, samples, solver, refinedMesh, runStressMPa,
      ...(verification?.status === 'done' && { verification: { threshold: verification.threshold, result: verification.result } }),
    }
  }
  return project
}

export function projectSlug3D(title: string) {
  return title.normalize('NFKD').replace(/\p{Mark}+/gu, '').toLowerCase()
    .replace(/[^\p{Letter}\p{Number}]+/gu, '-').replace(/^-|-$/g, '').slice(0, 100) || '3d'
}
