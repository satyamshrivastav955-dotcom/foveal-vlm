import { useEffect, useRef, useState } from 'react'

export type Memory = {
  id: number
  session_id: string
  level: 'caption' | 'event' | 'segment' | 'session'
  type: string
  text: string
  t_start: number
  t_end: number
  wall_start: number
  wall_end: number
  tracks: string[]
  confidence: number
  source: string
  thumb: string | null
  data: Record<string, unknown>
  ts: string
  ts_end: string
  wall: string | null
}

export type TimelineItem = {
  id: number; t: number; t_end: number; ts: string; ts_end: string; wall: string | null; type: string
  text: string; tracks: string[]; source: string; confidence: number; thumb: string | null; key: boolean
}

export type Track = { id: number; name: string; label: string; box: number[]; score: number }
export type MotionState = { track: string; speed: number; direction: string; posture: string; moving: boolean }

export type Metrics = {
  frames: number; fps: number; det_ms: number; fov_ms: number; vlm_calls: number; vlm_ms: number; vlm_tok_s: number
  prompt_tokens: number; gen_tokens: number; visual_tokens_foveated: number; visual_tokens_full: number
  kv_bytes: number; kv_bytes_fp16: number; fovea_fraction: number; stream_t: number; lag_s: number
  vram_mb: number; vram_peak_mb: number; gpu_queue: number; memories: number; events: number; captions: number
  segments: number; keyframes_seen: number; clips_fired: number; dropped: number
  history: { t: number; vlm_ms: number; fps: number; tok_fov: number; tok_full: number; kv: number; kv16: number; vram: number }[]
}

export type SessionRow = {
  id: string; kind: string; source: string; created: number; start_wall: number; status: string
  watch_list: string[]; n_memories: number; live: boolean
}

export type SystemInfo = {
  vlm: { model: string; weights: string; weights_mb: number; kv_cache: string; mock: boolean; load_s?: number }
  detector: string | null; embedder: string; vector_index: string
  gpu: { name: string; total_mb: number; used_mb: number; peak_mb: number } | null
  defaults: { watch_list: string[]; fovea: Record<string, number>; kv_bits: number; weight_quant: string }
}

export type Answer = {
  answer: string
  citations: { id: number; t: number; ts: string; wall: string; text: string; thumb: string | null; type: string }[]
  evidence: { id: number; line: string; t: number; thumb: string | null }[]
  plan: { t_from: number | null; t_to: number | null; anchor: string | null; chronological: boolean; ordinal: string | null }
  latency_ms: number
}

async function j<T>(r: Promise<Response>): Promise<T> {
  const res = await r
  if (!res.ok) throw new Error(`${res.status} ${await res.text()}`)
  return res.json() as Promise<T>
}

export const api = {
  system: () => j<SystemInfo>(fetch('/api/system')),
  sessions: () => j<SessionRow[]>(fetch('/api/sessions')),
  upload: (file: File, watch: string[], fovea: Record<string, number>, loop: boolean) => {
    const fd = new FormData()
    fd.append('file', file)
    fd.append('watch_list', JSON.stringify(watch))
    fd.append('fovea', JSON.stringify(fovea))
    fd.append('loop', String(loop))
    return j<{ id: string }>(fetch('/api/sessions/upload', { method: 'POST', body: fd }))
  },
  webcam: (index: number, watch: string[], fovea: Record<string, number>) =>
    j<{ id: string }>(fetch('/api/sessions/webcam', {
      method: 'POST', headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ index, watch_list: watch, fovea }),
    })),
  configure: (sid: string, body: { watch_list?: string[]; fovea?: Record<string, number> }) =>
    j(fetch(`/api/sessions/${sid}/config`, {
      method: 'PATCH', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(body),
    })),
  stop: (sid: string) => j(fetch(`/api/sessions/${sid}`, { method: 'DELETE' })),
  memories: (sid: string) => j<Memory[]>(fetch(`/api/sessions/${sid}/memories?limit=300`)),
  timeline: (sid: string) => j<TimelineItem[]>(fetch(`/api/sessions/${sid}/timeline`)),
  story: (sid: string) => j<{ narrative: string; timeline: TimelineItem[]; n_events: number }>(fetch(`/api/sessions/${sid}/story`)),
  query: (sid: string, question: string) => j<Answer>(fetch('/api/query', {
    method: 'POST', headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ session_id: sid, question }),
  })),
}

export type LiveState = {
  frameUrl: string | null
  ts: string; wall: string; t: number
  tracks: Track[]; motion: MotionState[]
  metrics: Metrics | null
  status: string
  feed: Memory[]
  events: Memory[]
  connected: boolean
}

const initial: LiveState = {
  frameUrl: null, ts: '00:00:00', wall: '', t: 0, tracks: [], motion: [], metrics: null, status: 'idle',
  feed: [], events: [], connected: false,
}

export function useLive(sid: string | null, view: string): LiveState {
  const [st, setSt] = useState<LiveState>(initial)
  const wsRef = useRef<WebSocket | null>(null)
  const urlRef = useRef<string | null>(null)

  useEffect(() => {
    setSt(initial)
    if (!sid) return
    let closed = false
    // preload history so a re-opened session shows its past
    api.memories(sid).then((ms) => {
      if (closed) return
      setSt((s) => ({
        ...s,
        feed: ms.filter((m) => m.level === 'caption' || m.level === 'segment').reverse().slice(0, 150),
        events: ms.filter((m) => m.level === 'event'),
      }))
    }).catch(() => {})
    const proto = location.protocol === 'https:' ? 'wss' : 'ws'
    const ws = new WebSocket(`${proto}://${location.host}/ws/${sid}`)
    ws.binaryType = 'blob'
    wsRef.current = ws
    ws.onopen = () => { setSt((s) => ({ ...s, connected: true })); ws.send(JSON.stringify({ view })) }
    ws.onclose = () => setSt((s) => ({ ...s, connected: false }))
    ws.onmessage = (ev) => {
      if (ev.data instanceof Blob) {
        const url = URL.createObjectURL(ev.data)
        if (urlRef.current) URL.revokeObjectURL(urlRef.current)
        urlRef.current = url
        setSt((s) => ({ ...s, frameUrl: url }))
        return
      }
      const msg = JSON.parse(ev.data)
      setSt((s) => {
        switch (msg.type) {
          case 'tick':
            return { ...s, ts: msg.ts, wall: msg.wall, t: msg.t, tracks: msg.tracks, motion: msg.motion }
          case 'metrics':
            return { ...s, metrics: msg.metrics, status: msg.status ?? s.status }
          case 'hello':
            return { ...s, metrics: msg.metrics, status: msg.session.status }
          case 'status':
            return { ...s, status: msg.status }
          case 'caption':
          case 'segment':
            return { ...s, feed: [msg.memory, ...s.feed].slice(0, 200) }
          case 'event': {
            const others = s.events.filter((e) => e.id !== msg.memory.id)
            return { ...s, events: [...others, msg.memory].sort((a, b) => a.t_start - b.t_start) }
          }
          default:
            return s
        }
      })
    }
    return () => { closed = true; ws.close() }
  }, [sid]) // eslint-disable-line react-hooks/exhaustive-deps

  useEffect(() => {
    const ws = wsRef.current
    if (ws && ws.readyState === WebSocket.OPEN) ws.send(JSON.stringify({ view }))
  }, [view])

  return st
}

export const fmtBytes = (b: number) =>
  b > 2 ** 30 ? `${(b / 2 ** 30).toFixed(2)} GB` : b > 2 ** 20 ? `${(b / 2 ** 20).toFixed(1)} MB` : `${(b / 1024).toFixed(0)} KB`

export const EVENT_COLORS: Record<string, string> = {
  enter: '#34d399', exit: '#f87171', fall: '#fb923c', jump: '#facc15', get_up: '#a3e635', lying: '#fdba74',
  start_moving: '#60a5fa', stop: '#94a3b8', action: '#a78bfa', change: '#f472b6', scene: '#64748b',
}
export const colorFor = (t: string) => EVENT_COLORS[t] ?? '#a78bfa'
