import { Camera, Film, Plus, Square, Upload, X } from 'lucide-react'
import { useRef, useState } from 'react'
import { api, type SessionRow } from '../api'

type Props = {
  sessions: SessionRow[]
  active: string | null
  onSelect: (sid: string) => void
  onStarted: (sid: string) => void
  watch: string[]
  setWatch: (w: string[]) => void
  fovea: Record<string, number>
  setFovea: (f: Record<string, number>) => void
}

const SLIDERS: { key: string; label: string; min: number; max: number; step: number }[] = [
  { key: 'pad', label: 'Fovea padding', min: 0, max: 0.6, step: 0.05 },
  { key: 'parafovea_px', label: 'Parafovea width (px)', min: 10, max: 200, step: 10 },
  { key: 'pixelate_factor', label: 'Periphery pixelation', min: 2, max: 24, step: 1 },
  { key: 'periphery_jpeg_q', label: 'Periphery JPEG quality', min: 5, max: 95, step: 5 },
]

export function SourcePanel({ sessions, active, onSelect, onStarted, watch, setWatch, fovea, setFovea }: Props) {
  const fileRef = useRef<HTMLInputElement>(null)
  const [newTerm, setNewTerm] = useState('')
  const [busy, setBusy] = useState(false)
  const [err, setErr] = useState<string | null>(null)
  const [loop, setLoop] = useState(false)
  const [cam, setCam] = useState(0)
  const activeRow = sessions.find((s) => s.id === active)

  const push = (w: string[], f = fovea) => {
    setWatch(w)
    if (active && activeRow?.live) api.configure(active, { watch_list: w, fovea: f }).catch(() => {})
  }
  const addTerm = () => {
    const t = newTerm.trim().toLowerCase()
    if (t && !watch.includes(t)) push([...watch, t])
    setNewTerm('')
  }
  const run = async (fn: () => Promise<{ id: string }>) => {
    setBusy(true); setErr(null)
    try { onStarted((await fn()).id) } catch (e) { setErr(String(e)) } finally { setBusy(false) }
  }

  return (
    <div className="flex h-full flex-col gap-3 overflow-hidden">
      <section className="panel">
        <div className="panel-title"><Film size={13} /> Source</div>
        <div className="space-y-2 p-3">
          <input ref={fileRef} type="file" accept="video/*" hidden onChange={(e) => {
            const f = e.target.files?.[0]
            if (f) run(() => api.upload(f, watch, fovea, loop))
            e.target.value = ''
          }} />
          <button className="btn-primary w-full" disabled={busy} onClick={() => fileRef.current?.click()}>
            <Upload size={15} /> Analyse a video file
          </button>
          <label className="flex items-center gap-2 text-xs text-ink-400">
            <input type="checkbox" checked={loop} onChange={(e) => setLoop(e.target.checked)} />
            loop file forever (infinite-stream demo)
          </label>
          <div className="flex gap-2">
            <select className="rounded-lg border border-ink-700 bg-ink-850 px-2 text-sm" value={cam}
              onChange={(e) => setCam(Number(e.target.value))}>
              {[0, 1, 2].map((i) => <option key={i} value={i}>cam {i}</option>)}
            </select>
            <button className="btn-ghost flex-1" disabled={busy} onClick={() => run(() => api.webcam(cam, watch, fovea))}>
              <Camera size={15} /> Live webcam
            </button>
          </div>
          {err && <p className="text-xs text-red-400 break-words">{err}</p>}
        </div>
      </section>

      <section className="panel">
        <div className="panel-title">Watch list <span className="normal-case tracking-normal text-ink-600">· Grounding DINO prompt</span></div>
        <div className="space-y-2 p-3">
          <div className="flex flex-wrap gap-1.5">
            {watch.map((w) => (
              <span key={w} className="chip border-fovea/40 text-fovea">
                {w}
                <button onClick={() => push(watch.filter((x) => x !== w))}><X size={11} /></button>
              </span>
            ))}
          </div>
          <div className="flex gap-1.5">
            <input className="min-w-0 flex-1 rounded-lg border border-ink-700 bg-ink-850 px-2 py-1.5 text-sm outline-none focus:border-accent"
              placeholder="add object… e.g. dog, backpack" value={newTerm}
              onChange={(e) => setNewTerm(e.target.value)} onKeyDown={(e) => e.key === 'Enter' && addTerm()} />
            <button className="btn-ghost px-2" onClick={addTerm}><Plus size={15} /></button>
          </div>
        </div>
      </section>

      <section className="panel">
        <div className="panel-title">Foveation</div>
        <div className="space-y-2.5 p-3">
          {SLIDERS.map((s) => (
            <label key={s.key} className="block text-xs">
              <div className="mb-1 flex justify-between text-ink-400"><span>{s.label}</span>
                <span className="font-mono text-ink-300">{fovea[s.key]}</span></div>
              <input type="range" className="w-full" min={s.min} max={s.max} step={s.step} value={fovea[s.key] ?? s.min}
                onChange={(e) => {
                  const f = { ...fovea, [s.key]: Number(e.target.value) }
                  setFovea(f)
                  if (active && activeRow?.live) api.configure(active, { fovea: f }).catch(() => {})
                }} />
            </label>
          ))}
        </div>
      </section>

      <section className="panel flex min-h-0 flex-1 flex-col">
        <div className="panel-title">Sessions</div>
        <div className="scroll-thin min-h-0 flex-1 space-y-1 overflow-y-auto p-2">
          {sessions.length === 0 && <p className="p-2 text-xs text-ink-600">No sessions yet.</p>}
          {sessions.map((s) => (
            <button key={s.id} onClick={() => onSelect(s.id)}
              className={`w-full rounded-lg px-2.5 py-2 text-left text-xs transition ${s.id === active ? 'bg-ink-800 ring-1 ring-accent/50' : 'hover:bg-ink-850'}`}>
              <div className="flex items-center justify-between gap-2">
                <span className="truncate font-medium text-ink-100">{s.source}</span>
                <span className={`flex items-center gap-1 ${s.live ? 'text-emerald-400' : 'text-ink-600'}`}>
                  {s.live && <span className="live-dot h-1.5 w-1.5 rounded-full bg-emerald-400" />}{s.status}
                </span>
              </div>
              <div className="mt-0.5 flex justify-between text-ink-600">
                <span>{new Date(s.start_wall * 1000).toLocaleString()}</span><span>{s.n_memories} mem</span>
              </div>
            </button>
          ))}
        </div>
        {activeRow?.live && (
          <div className="border-t border-ink-700/60 p-2">
            <button className="btn-ghost w-full text-red-300" onClick={() => api.stop(activeRow.id)}>
              <Square size={13} /> Stop session
            </button>
          </div>
        )}
      </section>
    </div>
  )
}
