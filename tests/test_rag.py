from datetime import datetime

from app.memory.store import Memory
from app.rag.answer import QAEngine
from app.rag.retriever import TemporalRetriever
from app.rag.story import StoryTeller
from app.rag.time_parser import parse_query, parse_time_token

START = datetime(2026, 12, 11, 13, 0, 0).timestamp()  # stream started at 13:00:00


def _seed(store):
    store.create_session("s", "file", "x", START, ["person"])
    evs = [(0, "enter", "person_1 appeared (left of frame)"),
           (20, "action", "person_1 walking towards the table wearing a red jacket"),
           (300, "jump", "person_1 jumped"),
           (320, "action", "person_1 picks up a blue bag"),
           (600, "fall", "person_1 appears to have fallen down"),
           (640, "exit", "person_1 left the view (right side)")]
    for t, ty, txt in evs:
        store.add(Memory("s", "event", ty, txt, t, t + 5, START + t, START + t + 5, ["person_1"], 0.8, "motion"))
        store.add(Memory("s", "caption", "description", f"clip: {txt}", t, t + 5, START + t, START + t + 5,
                         ["person_1"]))


def test_time_tokens():
    assert parse_time_token("1:05", None, 3600) == 65
    assert parse_time_token("90 seconds", None, None) == 90
    assert parse_time_token("2 min", None, None) == 120
    assert parse_time_token("1:05 pm", START, 700) == 300  # wall-clock 13:05 -> 5 min into stream
    assert parse_time_token("13:10", START, 700) == 600  # hh:mm interpreted as wall clock (in span)


def test_query_plans():
    p = parse_query("what happened between 0:10 and 1:00?")
    assert (p.t_from, p.t_to) == (10, 60) and p.chronological
    p = parse_query("what did he do after the person jumped?")
    assert p.anchor_dir == "after" and "jumped" in p.anchor_text
    p = parse_query("what happened in the last 2 minutes")
    assert p.recency_s == 120
    p = parse_query("who entered first?")
    assert p.ordinal == "first"


def test_retrieval_is_chronological_and_time_filtered(store):
    _seed(store)
    r = TemporalRetriever(store, top_k=5).retrieve("what happened between 4:00 and 11:00?", "s", START)
    ts = [m.t_start for m in r.items]
    assert ts == sorted(ts)
    assert all(235 <= m.t_end and m.t_start <= 660 for m in r.items)
    assert any(m.type == "fall" for m in r.items)


def test_anchor_resolution(store):
    _seed(store)
    r = TemporalRetriever(store, top_k=5).retrieve("what happened after the person jumped?", "s", START)
    assert r.anchor is not None and r.anchor.type == "jump"
    assert min(m.t_start for m in r.items if m.id != r.anchor.id) >= 300


def test_semantic_hit(store):
    _seed(store)
    r = TemporalRetriever(store, top_k=3).retrieve("when did someone pick up a bag?", "s", START)
    assert any("bag" in m.text for m in r.items)


def test_qa_without_llm_and_story(store):
    _seed(store)
    a = QAEngine(store, None).ask("tell me what happened", "s", START)
    assert "[00:05:00]" in a.answer and "[00:10:00]" in a.answer
    st = StoryTeller(store, None).tell("s")
    assert [t["type"] for t in st.timeline] == ["enter", "action", "jump", "action", "fall", "exit"]
    assert st.timeline[2]["wall"] == "13:05:00"


def test_count_question_gets_every_event_of_that_type(store):
    _seed(store)
    for t in (305, 310):  # three jumps in total
        store.add(Memory("s", "event", "jump", "person_1 jumped", t, t + 1, START + t, START + t + 1, ["person_1"],
                         0.8, "motion"))
    r = TemporalRetriever(store, top_k=2).retrieve("How many times did the person jump?", "s", START)
    assert sum(1 for m in r.items if m.type == "jump") == 3
