import { Eye, Radar, ScanEye, Video } from 'lucide-react'
import type { LiveState } from '../api'

const VIEWS = [
  { id: 'foveated', label: 'Foveated (VLM input)', icon: ScanEye },
  { id: 'raw', label: 'Raw', icon: Eye },
  { id: 'acuity', label: 'Acuity map', icon: Radar },
]

export function LiveView({ live, view, setView }: { live: LiveState; view: string; setView: (v: string) => void }) {
  const m = live.metrics
  const running = live.status === 'running'
  return (
    <section className="panel flex min-h-0 flex-1 flex-col overflow-hidden">
      <div className="panel-title justify-between">
        <span className="flex items-center gap-2"><Video size={13} /> Live perception</span>
        <div className="flex gap-1 normal-case tracking-normal">
          {VIEWS.map((v) => (
            <button key={v.id} onClick={() => setView(v.id)}
              className={`flex items-center gap-1 rounded-md px-2 py-1 text-[11px] ${view === v.id ? 'bg-accent/20 text-accent' : 'text-ink-400 hover:text-ink-100'}`}>
              <v.icon size={12} />{v.label}
            </button>
          ))}
        </div>
      </div>
      <div className="relative flex min-h-0 flex-1 items-center justify-center bg-black">
        {live.frameUrl ? (
          <img src={live.frameUrl} className="max-h-full max-w-full object-contain" alt="live" />
        ) : (
          <div className="text-center text-sm text-ink-600">
            <ScanEye className="mx-auto mb-2 opacity-40" size={42} />
            {live.status === 'idle' ? 'Start a session: upload a video or open the webcam.' :
              live.status === 'finished' ? 'Session finished. Ask questions about it on the right.' : 'Waiting for frames…'}
          </div>
        )}
        <div className="pointer-events-none absolute left-3 top-3 flex flex-col gap-1">
          <span className="rounded bg-black/70 px-2 py-1 font-mono text-xs text-fovea">
            {running && <span className="live-dot mr-1.5 inline-block h-2 w-2 rounded-full bg-red-500" />}
            {live.ts}{live.wall && <span className="text-ink-400"> · {live.wall}</span>}
          </span>
        </div>
        {live.tracks.length > 0 && (
          <div className="pointer-events-none absolute bottom-3 left-3 flex flex-wrap gap-1.5">
            {live.tracks.map((t) => {
              const mo = live.motion.find((x) => x.track === t.name)
              return (
                <span key={t.id} className="rounded bg-black/70 px-2 py-1 text-[11px]">
                  <b className="text-fovea">{t.name}</b>{' '}
                  {mo ? `${mo.moving ? `moving ${mo.direction}` : 'still'} · ${mo.posture}` : ''}
                </span>
              )
            })}
          </div>
        )}
        {m && (
          <div className="pointer-events-none absolute right-3 top-3 rounded bg-black/70 px-2 py-1 text-right font-mono text-[11px] text-ink-300">
            <div>{m.fps.toFixed(1)} fps · DINO {m.det_ms.toFixed(0)} ms</div>
            <div>fovea {(m.fovea_fraction * 100).toFixed(1)}% of pixels</div>
          </div>
        )}
      </div>
    </section>
  )
}
