import { writeFileSync } from 'node:fs'
import { createServer } from 'vite'

function parseArgs(argv) {
  const args = {
    single: undefined,
    runIndex: 0,
    cpuLoad: 0,
    out: undefined,
    scenarios: undefined,
    runs: undefined,
    skipFull: false,
    threads: undefined,
    dedup: undefined,
    name: undefined,
    compare: undefined,
  }
  for (let i = 0; i < argv.length; i++) {
    const a = argv[i]
    if (a === '--single') args.single = argv[++i]
    else if (a === '--run-index') args.runIndex = Number(argv[++i])
    else if (a === '--cpu-load') args.cpuLoad = Number(argv[++i])
    else if (a === '--out') args.out = argv[++i]
    else if (a === '--skip-full') args.skipFull = true
    else if (a.startsWith('--scenarios=')) args.scenarios = a.slice('--scenarios='.length).split(',').filter(Boolean)
    else if (a.startsWith('--runs=')) args.runs = Number(a.slice('--runs='.length))
    else if (a.startsWith('--threads=')) args.threads = a.slice('--threads='.length)
    else if (a === '--threads') args.threads = argv[++i]
    else if (a.startsWith('--dedup=')) args.dedup = a.slice('--dedup='.length)
    else if (a.startsWith('--name=')) args.name = a.slice('--name='.length)
    else if (a.startsWith('--compare=')) args.compare = a.slice('--compare='.length)
  }
  return args
}

const args = parseArgs(process.argv.slice(2))

const server = await createServer({
  server: { middlewareMode: true, hmr: false },
  appType: 'custom',
  logLevel: 'error',
})

try {
  if (args.single) {
    const mod = await server.ssrLoadModule('/perf/workerSingleRun.ts')
    const result = await mod.runSingleScenario(args.single, args.runIndex, args.cpuLoad, args.threads, args.dedup)
    if (args.out) {
      writeFileSync(args.out, JSON.stringify(result), 'utf8')
    } else {
      console.log(JSON.stringify(result, null, 2))
    }
  } else {
    const mod = await server.ssrLoadModule('/perf/harness.ts')
    await mod.runBenchmarkSuite({
      scenarioFilter: args.scenarios,
      runsOverride: args.runs,
      skipFull: args.skipFull,
      threads: args.threads,
      dedup: args.dedup,
      name: args.name,
      compare: args.compare,
    })
  }
} finally {
  await server.close()
}
