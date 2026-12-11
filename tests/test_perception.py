import numpy as np

from app.perception.detector import Detection
from app.perception.foveation import FoveaParams, acuity_map, foveate, visual_tokens
from app.perception.keyframes import ClipFrame, KeyframeGate
from app.perception.tracker import IoUTracker


def _textured(h=360, w=640, seed=0):
    rng = np.random.default_rng(seed)
    return rng.integers(0, 255, (h, w, 3), dtype=np.uint8)


def test_fovea_pixels_preserved_and_periphery_degraded():
    img = _textured()
    box = (200, 100, 300, 250)
    fv = foveate(img, [box], FoveaParams(pad=0.0))
    x1, y1, x2, y2 = box
    assert np.array_equal(fv.frame[y1:y2, x1:x2], img[y1:y2, x1:x2])  # fovea untouched
    # far periphery has much lower high-frequency energy than the original
    p_out = np.abs(np.diff(fv.frame[:, 550:].astype(int), axis=1)).mean()
    p_in = np.abs(np.diff(img[:, 550:].astype(int), axis=1)).mean()
    assert p_out < 0.5 * p_in
    assert 0 < fv.fovea_fraction < 0.2
    assert len(fv.crops) == 1 and fv.crops[0].shape[:2] == (150, 100)


def test_acuity_map_is_smooth_and_monotone():
    a = acuity_map((200, 400), [(180, 80, 220, 120)], parafovea_px=40)
    assert a[100, 200] == 1.0 and a[0, 0] == 0.0
    row = a[100, 220:400]
    assert np.all(np.diff(row) <= 1e-6)  # never increases away from the fovea
    assert np.max(np.abs(np.diff(row))) < 0.05  # no hard seams


def test_no_detection_fallback_degrades_everything():
    img = _textured()
    fv = foveate(img, [], FoveaParams())
    assert fv.fovea_fraction == 0 and not fv.crops
    assert not np.array_equal(fv.frame, img)


def test_visual_token_budget():
    full = visual_tokens(720, 1280, 16384 * 32 * 32)
    capped = visual_tokens(720, 1280, 256 * 28 * 28)
    assert full > 800 and capped <= 200 and capped < full / 4


def test_tracker_keeps_ids_and_reports_lifecycle():
    tr = IoUTracker(min_hits=2, max_misses=2)
    confirmed, lost_all = [], []
    for i in range(10):
        x = 100 + i * 10  # moving right
        _, new, lost = tr.update([Detection((x, 100, x + 50, 220), 0.9, "person")], i * 0.5)
        confirmed += new
        lost_all += lost
    assert len(confirmed) == 1 and confirmed[0].id == 1
    assert tr.active()[0].velocity[0] > 0  # learned rightward velocity
    for i in range(10, 14):
        _, _, lost = tr.update([], i * 0.5)
        lost_all += lost
    assert [t.id for t in lost_all] == [1]


def test_tracker_separates_two_people():
    tr = IoUTracker(min_hits=1)
    for i in range(5):
        tr.update([Detection((10, 10, 60, 120), 0.9, "person"), Detection((300, 10, 350, 120), 0.9, "person")], i)
    assert sorted(t.id for t in tr.active()) == [1, 2]


def test_keyframe_gate_heartbeat_and_events():
    g = KeyframeGate(clip_frames=4, heartbeat_s=3.0)
    img = _textured(90, 160)
    fired = []
    for i in range(80):
        t = i * 0.1
        g.push(ClipFrame(img, t, t, [], []), img, {"enter"} if i == 40 else None)
        ok, why = g.should_fire(t, watching=True)
        if ok:
            clip = g.take_clip(t)
            assert 1 <= len(clip) <= 4
            fired.append((round(t, 1), why))
    assert fired[0][1] == {"start"}
    assert any("enter" in w for _, w in fired)
    assert any(w == {"heartbeat"} for _, w in fired)
