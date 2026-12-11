import { Activity } from 'lucide-react'
import { Area, AreaChart, Bar, BarChart, CartesianGrid, Legend, ResponsiveContainer, Tooltip, XAxis, YAxis } from 'recharts'
import { fmtBytes, type Metrics } from '../api'

function Stat({ label, value, sub, accent }: { label: string; value: string; sub?: string; accent?: boolean }) {
  return (
    <div className="rounded-lg border border-ink-700/70 bg-ink-850 px-3 py-2">
      <div className="text-[10px] uppercase tracking-wider text-ink-400">{label}</div>
      <div className={`font-mono text-lg ${accent ? 'text-fovea' : 'text-ink-100'}`}>{value}</div>
      {sub && <div className="text-[10px] text-ink-600">{sub}</div>}
    </div>
  )
}

const tip = { contentStyle: { background: '#0c1017', border: '1px solid #222b3b', fontSize: 11 }, labelStyle: { color: '#7d8aa3' } }

export function MetricsPanel({ m }: { m: Metrics | null }) {
  const tokSave = m && m.visual_tokens_full ? 1 - m.visual_tokens_foveated / m.visual_tokens_full : 0
  const kvRatio = m && m.kv_bytes ? m.kv_bytes_fp16 / m.kv_bytes : 0
  const hist = m?.history ?? []
  return (
    <section className="panel shrink-0">
      <div className="panel-title"><Activity size={13} /> Optimization telemetry</div>
      <div className="grid grid-cols-6 gap-2 p-3">
        <Stat label="VLM latency" value={m ? `${(m.vlm_ms / 1000).toFixed(2)} s` : '–'} sub={m ? `${m.vlm_tok_s} tok/s · ${m.vlm_calls} calls` : ''} />
        <Stat label="Visual tokens / clip" value={m ? `${m.visual_tokens_foveated}` : '–'} sub={m ? `vs ${m.visual_tokens_full} full-res` : ''} />
        <Stat label="Tokens saved" value={m ? `${(tokSave * 100).toFixed(0)}%` : '–'} sub="by foveation + pixel budget" accent />
        <Stat label="KV cache" value={m && m.kv_bytes ? fmtBytes(m.kv_bytes) : '–'} sub={m && m.kv_bytes ? `fp16 would be ${fmtBytes(m.kv_bytes_fp16)}` : ''} />
        <Stat label="KV compression" value={kvRatio ? `${kvRatio.toFixed(2)}×` : '–'} sub="KIVI quantized" accent />
        <Stat label="GPU memory" value={m ? `${(m.vram_mb / 1024).toFixed(2)} GB` : '–'} sub={m ? `peak ${(m.vram_peak_mb / 1024).toFixed(2)} GB · queue ${m.gpu_queue}` : ''} />
      </div>
      <div className="grid grid-cols-3 gap-2 px-3 pb-3">
        <div className="h-32">
          <ResponsiveContainer>
            <AreaChart data={hist}>
              <CartesianGrid stroke="#161d2a" />
              <XAxis dataKey="t" tick={{ fontSize: 9, fill: '#7d8aa3' }} />
              <YAxis tick={{ fontSize: 9, fill: '#7d8aa3' }} width={34} />
              <Tooltip {...tip} />
              <Area type="monotone" dataKey="vlm_ms" name="VLM ms" stroke="#818cf8" fill="#818cf833" isAnimationActive={false} />
            </AreaChart>
          </ResponsiveContainer>
        </div>
        <div className="h-32">
          <ResponsiveContainer>
            <BarChart data={hist.slice(-20)}>
              <CartesianGrid stroke="#161d2a" />
              <XAxis dataKey="t" tick={{ fontSize: 9, fill: '#7d8aa3' }} />
              <YAxis tick={{ fontSize: 9, fill: '#7d8aa3' }} width={34} />
              <Tooltip {...tip} />
              <Legend wrapperStyle={{ fontSize: 10 }} />
              <Bar dataKey="tok_full" name="full-res tokens" fill="#334055" isAnimationActive={false} />
              <Bar dataKey="tok_fov" name="foveated tokens" fill="#5eead4" isAnimationActive={false} />
            </BarChart>
          </ResponsiveContainer>
        </div>
        <div className="h-32">
          <ResponsiveContainer>
            <AreaChart data={hist.map((h) => ({ ...h, kvMB: h.kv / 2 ** 20, kv16MB: h.kv16 / 2 ** 20 }))}>
              <CartesianGrid stroke="#161d2a" />
              <XAxis dataKey="t" tick={{ fontSize: 9, fill: '#7d8aa3' }} />
              <YAxis tick={{ fontSize: 9, fill: '#7d8aa3' }} width={34} />
              <Tooltip {...tip} />
              <Legend wrapperStyle={{ fontSize: 10 }} />
              <Area type="monotone" dataKey="kv16MB" name="fp16 KV MB" stroke="#64748b" fill="#64748b22" isAnimationActive={false} />
              <Area type="monotone" dataKey="kvMB" name="quantized KV MB" stroke="#5eead4" fill="#5eead433" isAnimationActive={false} />
            </AreaChart>
          </ResponsiveContainer>
        </div>
      </div>
    </section>
  )
}
