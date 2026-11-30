declare module 'occt-import-js' {
  interface OcctImporter {
    ReadStepFile(data: Uint8Array, options: {
      linearUnit: 'millimeter'
      linearDeflectionType: 'bounding_box_ratio'
      linearDeflection: number
      angularDeflection: number
    }): {
      success: boolean
      meshes?: { attributes: { position: { array: number[] } }; index: { array: number[] };
        brep_faces?: { first: number; last: number }[] }[]
    }
  }

  export default function createOcct(options: {
    locateFile?: (path: string) => string
    wasmBinary?: ArrayBuffer
    print?: (message: string) => void
    printErr?: (message: string) => void
  }): Promise<OcctImporter>
}
