import type { ImplicitColorMode, ImplicitRenderQuality } from './implicitShader'

export const viewChoices3D = [
  ['auto', 'auto3d', 'hint3dAuto'], ['cad', 'smoothCad3d', 'hint3dCAD'],
  ['stress', 'implicitStress3d', 'hint3dStress'], ['voxels', 'femMesh3d', 'hint3dFemMesh'],
  ['density', 'meshDensity3d', 'hint3dMeshDensity'],
] as const

export const implicitFinishes3D = [
  ['titanium', 'liquidTitanium3d'], ['blastedTitanium', 'blastedTitanium3d'], ['aluminum', 'aluminum3d'],
  ['bone', 'organicBone3d'], ['stress', 'stressMap3d'],
] as const satisfies readonly (readonly [ImplicitColorMode, string])[]

export const renderQualities3D = [
  ['auto', 'renderQualityAuto3d'], ['draft', 'renderQualityDraft3d'], ['studio', 'renderQualityStudio3d'],
] as const satisfies readonly (readonly ['auto' | ImplicitRenderQuality, string])[]

export const solverControlRanges3D = {
  volFrac: [0.02, 1, 0.01], rmin: [1, 4, 0.1], penal: [1, 5, 0.1],
  moveLimit: [0.01, 0.35, 0.01], maxIter: [1, 250, 1], changeTol: [0, 0.05, 0.001],
} as const

export const maxStressLimit3D = 10_000
