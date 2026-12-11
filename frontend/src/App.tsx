import { Cpu, Database, ScanEye } from 'lucide-react'
import { useCallback, useEffect, useState } from 'react'
import { api, useLive, type SessionRow, type SystemInfo } from './api'
import { LiveView } from './components/LiveView'
import { MetricsPanel } from './components/MetricsPanel'
import { RightPanel } from './components/RightPanel'
import { SourcePanel } from './components/SourcePanel'
import { Timeline } from './components/Timeline'

export default function App() {
  const [sys, setSys] = useState<SystemInfo | null>(null)
  const [sysErr, setSysErr] = useState(false)
  const [sessions, setSessions] = useState<SessionRow[]>([])
  const [active, setActive] = useState<string | null>(null)
  const [view, setView] = useState('foveated')
  const [watch, setWatch] = useState<string[]>(['person'])
  const [fovea, setFovea] = useState<Record<string, number>>({})
  const live = useLive(active, view)

  const refresh = useCallback(() => api.sessions().then(setSessions).catch(() => {}), [])
  useEffect(() => {
    // the backend may still be loading models: retry until it answers
    let stop = false
    let timer: ReturnType<typeof setTimeout>
    const load = () => api.system().then((s) => {
      if (stop) return
      setSys(s); setSysErr(false)
      setWatch(s.defaults.watch_list)
      setFovea(s.defaults.fovea)
    }).catch(() => { if (!stop) { setSysErr(true); timer = setTimeout(load, 2000) } })
    load()
    refresh()
    const id = setInterval(refresh, 4000)
    return () => { stop = true; clearTimeout(timer); clearInterval(id) }
  }, [refresh])
  useEffect(() => { if (!active && sessions.length) setActive(sessions[0].id) }, [sessions, active])

  return (
    <div className="flex h-full flex-col">
      <header className="flex shrink-0 items-center justify-between border-b border-ink-700/60 bg-ink-900/60 px-5 py-2.5">
        <div className="flex items-center gap-3">
          <div className="flex h-8 w-8 items-center justify-center rounded-lg bg-gradient-to-br from-fovea to-accent text-ink-950">
            <ScanEye size={18} />
          </div>
          <div>
            <h1 className="text-sm font-semibold tracking-tight">FovealVLM</h1>
            <p className="text-[11px] text-ink-400">Foveated streaming VLM · temporal RAG memory</p>
          </div>
        </div>
        <div className="flex items-center gap-2 text-[11px]">
          {sysErr && <span className="chip border-red-500/50 text-red-300">backend offline</span>}
          {sys && (
            <>
              <span className="chip"><Cpu size={11} />{sys.vlm.model.split('/').pop()}</span>
              <span className="chip">weights {sys.vlm.weights} · {sys.vlm.weights_mb} MB</span>
              <span className="chip border-fovea/40 text-fovea">KV {sys.vlm.kv_cache}</span>
              <span className="chip">DINO {sys.detector ? 'tiny' : 'off'}</span>
              <span className="chip"><Database size={11} />{sys.vector_index.replace('Index', '')} + SQLite</span>
              {sys.gpu && <span className="chip">{sys.gpu.name.replace('NVIDIA GeForce ', '')} · {(sys.gpu.total_mb / 1024).toFixed(0)} GB</span>}
              {sys.vlm.mock && <span className="chip border-amber-500/60 text-amber-300">MOCK VLM</span>}
            </>
          )}
        </div>
      </header>

      <main className="grid min-h-0 flex-1 grid-cols-[270px_minmax(0,1fr)_400px] gap-3 p-3">
        <SourcePanel sessions={sessions} active={active} onSelect={setActive}
          onStarted={(sid) => { setActive(sid); refresh() }} watch={watch} setWatch={setWatch} fovea={fovea} setFovea={setFovea} />
        <div className="flex min-h-0 flex-col gap-3">
          <LiveView live={live} view={view} setView={setView} />
          <Timeline events={live.events} now={live.t || live.metrics?.stream_t || 0} />
          <MetricsPanel m={live.metrics} />
        </div>
        <RightPanel sid={active} feed={live.feed} />
      </main>
    </div>
  )
}
