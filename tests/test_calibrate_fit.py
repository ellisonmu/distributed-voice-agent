from voiceagent.analysis.calibrate import _fit_stage


def test_sparse_overloaded_tail_does_not_drag_the_fit():
    # Linear 1.8 s + 0.35 s per request up to 8 in flight, then a sparse, scattered overload tail.
    samples = [(i, 1.8 + 0.35 * i) for i in range(9) for _ in range(6)]
    samples += [(i, 13.0) for i in range(10, 20) for _ in range(3)]
    p = _fit_stage(samples, min_per_level=5)
    assert abs(p["base_s"] - 1.8) < 1e-6 and abs(p["per_inflight_s"] - 0.35) < 1e-6
    assert p["max_inflight_fitted"] == 8 and p["samples_used"] == 54


def test_falls_back_to_all_levels_when_none_has_enough_samples():
    p = _fit_stage([(0, 1.0), (1, 1.5)], min_per_level=5)
    assert abs(p["base_s"] - 1.0) < 1e-6 and abs(p["per_inflight_s"] - 0.5) < 1e-6
