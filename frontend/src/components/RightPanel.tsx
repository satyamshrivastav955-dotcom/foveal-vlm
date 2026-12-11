import { BookOpen, Loader2, MessageSquare, Rows3, Send, Sparkles } from 'lucide-react'
import { useEffect, useRef, useState } from 'react'
import { api, colorFor, type Answer, type Memory, type TimelineItem } from '../api'

type Msg = { role: 'user' | 'assistant'; text: string; answer?: Answer }

const SUGGESTIONS = [
  'What happened? Tell me in order with timestamps.',
  'When did the first person enter?',
  'What happened after the person fell?',
  'What happened in the last 2 minutes?',
  'Describe the people you saw.',
]

function Rich({ text }: { text: string }) {
  // timestamps become chips, **bold** becomes <strong>, markdown bullets/headings are tidied
  const clean = text.replace(/^#+\s*/gm, '').replace(/^\s*[-*]\s+/gm, '• ')
  const parts = clean.split(/(\[\d{2}:\d{2}:\d{2}\]|\*\*[^*]+\*\*)/g)
  return (
    <p className="whitespace-pre-wrap text-sm leading-relaxed">
      {parts.map((p, i) =>
        /^\[\d{2}:\d{2}:\d{2}\]$/.test(p) ? (
          <span key={i} className="ts rounded bg-fovea/10 px-1">{p}</span>
        ) : /^\*\*[^*]+\*\*$/.test(p) ? (
          <strong key={i} className="text-ink-100">{p.slice(2, -2)}</strong>
        ) : (
          p
        ),
      )}
    </p>
  )
}

function Chat({ sid }: { sid: string | null }) {
  const [msgs, setMsgs] = useState<Msg[]>([])
  const [q, setQ] = useState('')
  const [busy, setBusy] = useState(false)
  const end = useRef<HTMLDivElement>(null)
  useEffect(() => { setMsgs([]) }, [sid])
  useEffect(() => { end.current?.scrollIntoView({ behavior: 'smooth' }) }, [msgs])

  const ask = async (question: string) => {
    if (!sid || !question.trim()) return
    setMsgs((m) => [...m, { role: 'user', text: question }])
    setQ(''); setBusy(true)
    try {
      const a = await api.query(sid, question)
      setMsgs((m) => [...m, { role: 'assistant', text: a.answer, answer: a }])
    } catch (e) {
      setMsgs((m) => [...m, { role: 'assistant', text: `Error: ${e}` }])
    } finally { setBusy(false) }
  }

  return (
    <div className="flex min-h-0 flex-1 flex-col">
      <div className="scroll-thin min-h-0 flex-1 space-y-3 overflow-y-auto p-3">
        {msgs.length === 0 && (
          <div className="space-y-2">
            <p className="text-xs text-ink-400">Ask anything the VLM has observed. Answers are grounded in the timestamped memory and cite times.</p>
            {SUGGESTIONS.map((s) => (
              <button key={s} disabled={!sid} onClick={() => ask(s)}
                className="block w-full rounded-lg border border-ink-700 px-3 py-2 text-left text-xs text-ink-300 hover:border-accent/60 hover:text-ink-100 disabled:opacity-40">{s}</button>
            ))}
          </div>
        )}
        {msgs.map((m, i) => (
          <div key={i} className={m.role === 'user' ? 'ml-8 rounded-xl bg-accent/15 px-3 py-2 text-sm' : 'mr-2'}>
            {m.role === 'user' ? m.text : (
              <div className="space-y-2">
                <Rich text={m.text} />
                {m.answer && (
                  <>
                    {m.answer.citations.length > 0 && (
                      <div className="flex gap-2 overflow-x-auto pb-1 scroll-thin">
                        {m.answer.citations.map((c) => (
                          <div key={c.id} className="w-28 shrink-0 rounded-lg border border-ink-700 bg-ink-850 p-1">
                            {c.thumb && <img src={c.thumb} className="mb-1 h-16 w-full rounded object-cover" alt="" />}
                            <div className="ts">{c.ts}</div>
                            <div className="line-clamp-2 text-[10px] text-ink-400">{c.text}</div>
                          </div>
                        ))}
                      </div>
                    )}
                    <details className="text-[11px] text-ink-600">
                      <summary className="cursor-pointer">
                        {m.answer.evidence.length} memories retrieved · {m.answer.latency_ms} ms
                        {m.answer.plan.anchor && ` · anchor: "${m.answer.plan.anchor}"`}
                        {m.answer.plan.t_from != null && ` · window ${Math.round(m.answer.plan.t_from)}s–${m.answer.plan.t_to != null ? Math.round(m.answer.plan.t_to) + 's' : 'now'}`}
                      </summary>
                      <div className="mt-1 space-y-0.5 font-mono">{m.answer.evidence.map((e) => <div key={e.id}>{e.line}</div>)}</div>
                    </details>
                  </>
                )}
              </div>
            )}
          </div>
        ))}
        {busy && <div className="flex items-center gap-2 text-xs text-ink-400"><Loader2 className="animate-spin" size={14} /> retrieving & reasoning…</div>}
        <div ref={end} />
      </div>
      <form className="flex gap-2 border-t border-ink-700/60 p-2" onSubmit={(e) => { e.preventDefault(); ask(q) }}>
        <input className="min-w-0 flex-1 rounded-lg border border-ink-700 bg-ink-850 px-3 py-2 text-sm outline-none focus:border-accent"
          placeholder={sid ? 'Ask about the video…' : 'Select a session first'} value={q} onChange={(e) => setQ(e.target.value)} disabled={!sid} />
        <button className="btn-primary px-3" disabled={!sid || busy}><Send size={15} /></button>
      </form>
    </div>
  )
}

function Story({ sid }: { sid: string | null }) {
  const [story, setStory] = useState<{ narrative: string; timeline: TimelineItem[] } | null>(null)
  const [busy, setBusy] = useState(false)
  useEffect(() => { setStory(null) }, [sid])
  const tell = async () => {
    if (!sid) return
    setBusy(true)
    try { setStory(await api.story(sid)) } finally { setBusy(false) }
  }
  return (
    <div className="scroll-thin min-h-0 flex-1 space-y-3 overflow-y-auto p-3">
      <button className="btn-primary w-full" onClick={tell} disabled={!sid || busy}>
        {busy ? <Loader2 className="animate-spin" size={15} /> : <Sparkles size={15} />} Tell me the whole story
      </button>
      {story && (
        <>
          <div className="rounded-lg border border-ink-700 bg-ink-850 p-3"><Rich text={story.narrative} /></div>
          <div className="text-[11px] font-semibold uppercase tracking-wider text-ink-400">Exact event log</div>
          <ol className="relative ml-2 border-l border-ink-700">
            {story.timeline.filter((t) => t.key).map((t) => (
              <li key={t.id} className="mb-3 ml-4">
                <span className="absolute -left-[5px] mt-1 h-2.5 w-2.5 rounded-full" style={{ background: colorFor(t.type) }} />
                <div className="flex items-center gap-2">
                  <span className="ts">{t.ts}</span>
                  {t.wall && <span className="text-[10px] text-ink-600">{t.wall}</span>}
                  <span className="text-[10px]" style={{ color: colorFor(t.type) }}>{t.type}</span>
                </div>
                <p className="text-xs text-ink-300">{t.text}</p>
              </li>
            ))}
          </ol>
        </>
      )}
    </div>
  )
}

function Feed({ feed }: { feed: Memory[] }) {
  return (
    <div className="scroll-thin min-h-0 flex-1 space-y-2 overflow-y-auto p-3">
      {feed.length === 0 && <p className="text-xs text-ink-600">Dense VLM descriptions stream in here.</p>}
      {feed.map((m) => (
        <div key={m.id} className={`flex gap-2 rounded-lg border p-2 ${m.level === 'segment' ? 'border-accent/40 bg-accent/5' : 'border-ink-700 bg-ink-850'}`}>
          {m.thumb && <img src={m.thumb} className="h-14 w-20 shrink-0 rounded object-cover" alt="" />}
          <div className="min-w-0">
            <div className="flex items-center gap-2">
              <span className="ts">{m.ts}–{m.ts_end}</span>
              {m.level === 'segment' && <span className="text-[10px] uppercase text-accent">segment summary</span>}
            </div>
            <p className="text-xs text-ink-300">{m.text}</p>
            {Array.isArray(m.data?.entities) && (m.data.entities as { id: string; action: string }[]).length > 0 && (
              <div className="mt-1 flex flex-wrap gap-1">
                {(m.data.entities as { id: string; action: string }[]).map((e, i) => (
                  <span key={i} className="chip py-0 text-[10px]" style={{ borderColor: '#334055' }}>
                    <b className="text-fovea">{e.id}</b> {e.action}
                  </span>
                ))}
              </div>
            )}
          </div>
        </div>
      ))}
    </div>
  )
}

export function RightPanel({ sid, feed }: { sid: string | null; feed: Memory[] }) {
  const [tab, setTab] = useState<'chat' | 'story' | 'feed'>('chat')
  const tabs = [
    { id: 'chat', label: 'Ask', icon: MessageSquare },
    { id: 'story', label: 'Story', icon: BookOpen },
    { id: 'feed', label: `Captions (${feed.length})`, icon: Rows3 },
  ] as const
  return (
    <section className="panel flex h-full min-h-0 flex-col overflow-hidden">
      <div className="flex border-b border-ink-700/60">
        {tabs.map((t) => (
          <button key={t.id} onClick={() => setTab(t.id)}
            className={`flex flex-1 items-center justify-center gap-1.5 py-2.5 text-xs font-medium ${tab === t.id ? 'border-b-2 border-accent text-ink-100' : 'text-ink-400 hover:text-ink-100'}`}>
            <t.icon size={13} />{t.label}
          </button>
        ))}
      </div>
      {tab === 'chat' && <Chat sid={sid} />}
      {tab === 'story' && <Story sid={sid} />}
      {tab === 'feed' && <Feed feed={feed} />}
    </section>
  )
}
