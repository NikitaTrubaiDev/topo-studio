/// <reference types="node" />

import tailwindcss from '@tailwindcss/vite'
import react from '@vitejs/plugin-react'
import { defineConfig, type Plugin } from 'vite'

function occtWorkerBrowserBuiltins(): Plugin {
  const virtual = '\0occt-unused-node-builtin'
  return {
    name: 'occt-worker-browser-builtins',
    enforce: 'pre',
    resolveId(id, importer) {
      // The Emscripten bundle only uses these modules in its Node.js branch.
      if ((id === 'path' || id === 'crypto') && importer?.replaceAll('\\', '/').endsWith('/occt-import-js/dist/occt-import-js.js')) return virtual
    },
    load(id) { if (id === virtual) return 'export default {}' },
  }
}

// Cross-origin isolation enables SharedArrayBuffer for the parallel 3D solver (Phase 18.6b).
// All app resources are same-origin, so require-corp blocks nothing.
const isolation = { 'Cross-Origin-Opener-Policy': 'same-origin', 'Cross-Origin-Embedder-Policy': 'require-corp' }

export default defineConfig({
  base: process.env.GITHUB_ACTIONS ? '/topo-studio/' : '/',
  // GitHub Pages cannot send headers: that build registers public/coi-sw.js instead.
  define: { __COI_SERVICE_WORKER__: JSON.stringify(!!process.env.GITHUB_ACTIONS) },
  server: { headers: isolation },
  preview: { headers: isolation },
  worker: { format: 'es', plugins: () => [occtWorkerBrowserBuiltins()] },
  plugins: [react(), tailwindcss()],
  // Pre-bundle OCCT on the dev server to avoid reloading the page on the first STEP import.
  optimizeDeps: { include: ['occt-import-js'] },
  build: {
    rolldownOptions: {
      output: {
        codeSplitting: { groups: [
          { name: 'dictionaries', test: /[\\/]src[\\/]i18n[\\/]dictionaries\.ts$/ },
          { name: 'three-core', test: /three[\\/]build[\\/]three\.core\.js$/ },
          { name: 'three-renderer', test: /three[\\/]build[\\/]three\.module\.js$/ },
        ] },
      },
    },
  },
})
