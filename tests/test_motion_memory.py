from app.memory.event_builder import EventBuilder, similar
from app.memory.hierarchy import HierarchicalMemory
from app.memory.motion import MotionAnalyzer, detect_fall, detect_jump
from app.perception.tracker import Track, TrackPoint

import numpy as np


def _pts(seq):
    return [TrackPoint(t, cx, cy, w, h) for t, cx, cy, w, h in seq]


def test_jump_detected_on_up_down_centroid():
    seq = [(i * 0.1, 300, 300 - (60 if 3 <= i <= 5 else 0), 60, 180) for i in range(10)]
    assert detect_jump(_pts(seq))
    flat = [(i * 0.1, 300, 300, 60, 180) for i in range(10)]
    assert not detect_jump(_pts(flat))


def test_fall_detected_on_aspect_flip_and_drop():
    up = [(i * 0.1, 300, 250, 60, 180) for i in range(5)]
    down = [(0.5 + i * 0.1, 300, 340, 180, 60) for i in range(5)]
    assert detect_fall(_pts(up + down))
    assert not detect_fall(_pts(up + up))


def test_motion_analyzer_emits_fall_once():
    ma = MotionAnalyzer(cooldown_s=5)
    tr = Track(1, "person", np.array([270, 160, 330, 340.0]), 0.9, 0, 0)
    events = []
    for i in range(30):
        t = i * 0.1
        if i < 15:
            p = TrackPoint(t, 300, 250, 60, 180)
        else:
            p = TrackPoint(t, 300, 340, 180, 60)
        tr.history.append(p)
        events += ma.update([tr], t)
    types = [e.type for e in events]
    assert types.count("fall") == 1


def test_event_merging_extends_same_action(store):
    store.create_session("s", "file", "x", 0, ["person"])
    eb = EventBuilder(store, "s")
    d = {"summary": "a person walks", "entities": [{"id": "person_1", "action": "walking across the room"}]}
    eb.add_description(d, 0, 2, 0, 2, None, ["person_1"], [])
    eb.add_description(d, 3, 5, 3, 5, None, ["person_1"], [])
    eb.add_description({"summary": "sits", "entities": [{"id": "person_1", "action": "sitting on a chair"}]},
                       6, 8, 6, 8, None, ["person_1"], [])
    ev = store.list("s", ["event"])
    assert [e.text for e in ev] == ["person_1 walking across the room", "person_1 sitting on a chair"]
    assert ev[0].t_end == 5  # merged span
    assert len(store.list("s", ["caption"])) == 3


def test_motion_and_vlm_fusion(store):
    from app.memory.motion import MotionEvent

    store.create_session("s", "file", "x", 0, ["person"])
    eb = EventBuilder(store, "s")
    eb.add_motion(MotionEvent(10.0, "fall", "person_1", "person_1 appears to have fallen down", 0.75), 10.0)
    eb.add_description({"summary": "x", "entities": [{"id": "person_1", "action": "falls to the floor"}]},
                       9.0, 11.0, 9, 11, None, ["person_1"], [])
    ev = store.list("s", ["event"])
    assert len(ev) == 1 and ev[0].source == "both" and ev[0].confidence > 0.9


def test_similarity():
    assert similar("walking across the room", "walking across room slowly")
    assert not similar("walking", "lying on the floor")


def test_hierarchy_segments_without_llm(store):
    store.create_session("s", "file", "x", 0, ["person"])
    eb = EventBuilder(store, "s")
    h = HierarchicalMemory(store, "s", None, segment_s=10, per_rollup=2)
    for i in range(6):
        eb.add_description({"summary": f"clip {i}", "entities": [{"id": "p", "action": f"action number {i} unique"}]},
                           i * 5, i * 5 + 4, i * 5, i * 5 + 4, None, [], [])
        h.maybe_close_segment(i * 5 + 4, i * 5 + 4)
    assert store.count("s", "segment") >= 2
    assert store.count("s", "session") >= 1
    assert h.rolling_summary


def test_vlm_backreferences_and_noops_are_not_events():
    from app.memory.event_builder import is_noop, keyword_type
    assert keyword_type("person_1 falls to the floor") == "fall"
    assert keyword_type("person_1 is walking again after the fall") is None
    assert keyword_type("has jumped earlier and now stands") is None
    assert keyword_type("person_1 jumps in place") == "jump"
    assert keyword_type("person_1 is no longer visible") == "exit"
    assert is_noop("none") and is_noop("No significant change.") and is_noop("The person remains stationary")
    assert not is_noop("person_1 picks up a bag")


def test_vlm_lying_claim_contradicted_by_sensor_is_dropped(store):
    from app.memory.event_builder import EventBuilder
    store.create_session("s", "file", "x", 0.0, ["person"])
    eb = EventBuilder(store, "s")
    desc = {"summary": "p", "entities": [{"id": "person_1", "action": "lying motionless on the floor"}],
            "notable_change": "person_1 is lying on the floor"}
    out = eb.add_description(desc, 10, 12, 10, 12, None, ["person_1"], [], {"person_1": "upright"})
    assert not any(m.type == "lying" for m in out)
    out = eb.add_description(desc, 20, 22, 20, 22, None, ["person_1"], [], {"person_1": "lying"})
    assert any(m.type == "lying" for m in out)
