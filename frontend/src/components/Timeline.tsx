import { GitCommitHorizontal } from 'lucide-react'
import { useMemo, useState } from 'react'
import { colorFor, type Memory } from '../api'

export function Timeline({ events, now }: { events: Memory[]; now: number }) {
  const [sel, setSel] = useState<Memory | null>(null)
  const shown = events.filter((e) => e.type !== 'scene')
  const span = Math.max(now, ...shown.map((e) => e.t_end), 10)
  const lanes = useMemo(() => {
    const names = Array.from(new Set(shown.flatMap((e) => (e.tracks.length ? e.tracks : ['scene']))))
    return names.slice(0, 6)
  }, [shown])
  const types = Array.from(new Set(shown.map((e) => e.type)))
  const pct = (t: number) => `${(t / span) * 100}%`
  const ticks = Array.from({ length: 6 }, (_, i) => (span * i) / 5)
  const fmt = (s: number) => `${String(Math.floor(s / 60)).padStart(2, '0')}:${String(Math.floor(s % 60)).padStart(2, '0')}`

  return (
    <section className="panel shrink-0">
      <div className="panel-title justify-between">
        <span className="flex items-center gap-2"><GitCommitHorizontal size={13} /> Event timeline</span>
        <span className="flex flex-wrap gap-2 normal-case tracking-normal">
          {types.map((t) => (
            <span key={t} className="flex items-center gap-1 text-[10px] text-ink-400">
              <span className="h-2 w-2 rounded-full" style={{ background: colorFor(t) }} />{t}
            </span>
          ))}
        </span>
      </div>
      <div className="px-4 pb-2 pt-3">
        <div className="relative">
          {lanes.length === 0 && <div className="py-4 text-center text-xs text-ink-600">Events will appear here as they are observed.</div>}
          {lanes.map((lane) => (
            <div key={lane} className="relative mb-1.5 flex h-6 items-center">
              <span className="w-20 shrink-0 truncate pr-2 text-[11px] text-ink-400">{lane}</span>
              <div className="relative h-full flex-1 rounded bg-ink-850">
                {shown.filter((e) => (e.tracks.length ? e.tracks.includes(lane) : lane === 'scene')).map((e) => {
                  const w = Math.max(((e.t_end - e.t_start) / span) * 100, 0)
                  return (
                    <button key={e.id} title={`[${e.ts}] ${e.text}`} onClick={() => setSel(e)}
                      className="absolute top-1/2 h-4 -translate-y-1/2 rounded-sm ring-ink-100 transition hover:ring-1"
                      style={{ left: pct(e.t_start), width: w > 0.6 ? `${w}%` : '8px', background: colorFor(e.type),
                        opacity: e.source === 'both' ? 1 : 0.75, outline: sel?.id === e.id ? '2px solid white' : undefined }} />
                  )
                })}
                <div className="absolute inset-y-0 w-px bg-red-500/80" style={{ left: pct(now) }} />
              </div>
            </div>
          ))}
          {lanes.length > 0 && (
            <div className="relative ml-20 mt-1 h-4">
              {ticks.map((t) => (
                <span key={t} className="absolute -translate-x-1/2 font-mono text-[10px] text-ink-600" style={{ left: pct(t) }}>{fmt(t)}</span>
              ))}
            </div>
          )}
        </div>
        {sel && (
          <div className="mt-2 flex gap-3 rounded-lg border border-ink-700 bg-ink-850 p-2">
            {sel.thumb && <img src={sel.thumb} className="h-20 rounded object-cover" alt="" />}
            <div className="min-w-0 text-xs">
              <div className="mb-1 flex items-center gap-2">
                <span className="ts">[{sel.ts}{sel.ts_end !== sel.ts ? ` → ${sel.ts_end}` : ''}]</span>
                {sel.wall && <span className="text-ink-600">{sel.wall}</span>}
                <span className="chip py-0" style={{ color: colorFor(sel.type) }}>{sel.type}</span>
                <span className="text-ink-600">{sel.source === 'both' ? 'motion + VLM' : sel.source} · {(sel.confidence * 100).toFixed(0)}%</span>
              </div>
              <p className="text-ink-100">{sel.text}</p>
            </div>
          </div>
        )}
      </div>
    </section>
  )
}
