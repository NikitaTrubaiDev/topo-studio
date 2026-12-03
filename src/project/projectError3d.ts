export class ProjectError3D extends Error {
  constructor(readonly code: 'json' | 'format' | 'version' | 'mode' | 'dimensions' | 'field', readonly field?: string) {
    super(field ? `${code}: ${field}` : code)
  }
}
