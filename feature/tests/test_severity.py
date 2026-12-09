from severity import Verdict, assess


def det(label, score, box=(10, 10, 30, 30)):
    return {"label": label, "score": score, "box": list(box)}


def test_clean_board_passes():
    r = assess([], 640, 640)
    assert r.verdict == Verdict.PASS
    assert r.defect_count == 0


def test_confident_open_rejects():
    r = assess([det("open", 0.97)])
    assert r.verdict == Verdict.REJECT


def test_weak_short_goes_to_review():
    r = assess([det("short", 0.35)])
    assert r.verdict == Verdict.REVIEW


def test_single_minor_defect_passes():
    r = assess([det("spur", 0.9)])
    assert r.verdict == Verdict.PASS


def test_two_minor_defects_review():
    r = assess([det("spur", 0.9), det("pin_hole", 0.8)])
    assert r.verdict == Verdict.REVIEW


def test_low_confidence_ignored():
    r = assess([det("open", 0.1)])
    assert r.verdict == Verdict.PASS
    assert r.ignored_low_confidence == 1


def test_label_aliases():
    r = assess([det("Mouse Bite", 0.9)])
    assert r.counts_by_class == {"mouse_bite": 1}


def test_density_metrics():
    r = assess([det("spur", 0.9)], 1000, 1000)
    assert r.defects_per_megapixel == 1.0
    assert r.defect_area_fraction > 0