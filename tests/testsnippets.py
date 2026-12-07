"""
Unit tests for feature resampling, diagonal cross-correlation, snippet consolidation,
and competitive non-maximum suppression.
"""

from pathlib import Path
import numpy as np
import pytest
from scipy.ndimage import uniform_filter1d

from core.coverage import compute_verified_coverage
from core.models import MatchedSnippet, StereoAudit, TrackAnalysis
from core.snippets import consolidate_snippets, find_snippets, resample_feature_matrix


def test_resample_feature_matrix_empty():
    feats = np.empty((25, 0), dtype=np.float32)
    res = resample_feature_matrix(feats, 1.5)
    assert res.size == 0


def test_resample_feature_matrix_identity():
    feats = np.ones((25, 20), dtype=np.float32)
    feats /= np.linalg.norm(feats, axis=0, keepdims=True)
    res = resample_feature_matrix(feats, 1.0)
    assert res.shape == feats.shape
    assert np.allclose(res, feats)


def test_resample_feature_matrix_ratios():
    feats = np.random.RandomState(42).randn(25, 100).astype(np.float32)
    feats /= np.linalg.norm(feats, axis=0, keepdims=True)

    res_2x = resample_feature_matrix(feats, 2.0)
    assert res_2x.shape == (25, 200)
    assert np.allclose(np.linalg.norm(res_2x, axis=0), 1.0, atol=1e-3)

    res_half = resample_feature_matrix(feats, 0.5)
    assert res_half.shape == (25, 50)
    assert np.allclose(np.linalg.norm(res_half, axis=0), 1.0, atol=1e-3)


def test_consolidate_snippets_merges_contiguous():
    s1 = MatchedSnippet(0.0, 10.0, 5.0, 15.0, 10.0, 10.0, 1.0, 0.90, 0.92, 0.88)
    s2 = MatchedSnippet(10.0, 20.0, 15.0, 25.0, 10.0, 10.0, 1.0, 0.80, 0.82, 0.78)
    s3 = MatchedSnippet(35.0, 45.0, 40.0, 50.0, 10.0, 10.0, 1.0, 0.95, 0.95, 0.95)

    merged = consolidate_snippets([s1, s2, s3], tolerance=1.5)
    assert len(merged) == 2
    assert merged[0].a_start == 0.0
    assert merged[0].a_end == 20.0
    assert merged[0].b_start == 5.0
    assert merged[0].b_end == 25.0
    assert merged[0].duration_a == 20.0
    assert pytest.approx(merged[0].composite_similarity, abs=1e-3) == 0.85
    assert merged[1].a_start == 35.0


def test_consolidate_snippets_rejects_offset_discontinuity():
    s1 = MatchedSnippet(0.0, 10.0, 5.0, 15.0, 10.0, 10.0, 1.0, 0.90, 0.90, 0.90)
    s2 = MatchedSnippet(11.2, 21.2, 14.0, 24.0, 10.0, 10.0, 1.0, 0.90, 0.90, 0.90)

    # a_gap is +1.2 and b_gap is -1.0 -> offset jumped by 2.2s (> 1.5s tolerance)
    merged = consolidate_snippets([s1, s2], tolerance=1.5)
    assert len(merged) == 2


def build_mock_track(duration: float, features: np.ndarray, bpm: float = 120.0) -> TrackAnalysis:
    stereo = StereoAudit(2, "Stereo (2 ch)", 1.0, 1.0, 0.0, 0.0, -99.9, False)
    chroma = features[:12, :].copy()
    chroma /= np.maximum(np.linalg.norm(chroma, axis=0, keepdims=True), 1e-9)
    timbre = features[12:25, :].copy()
    timbre /= np.maximum(np.linalg.norm(timbre, axis=0, keepdims=True), 1e-9)
    return TrackAnalysis(
        path=Path("mock.wav"),
        duration=duration,
        sample_rate=22050,
        bpm=bpm,
        key="C maj",
        lufs=-14.0,
        lra=6.0,
        sample_peak_dbfs=-0.5,
        true_peak_dbtp=-0.2,
        crest_factor_db=12.0,
        stereo=stereo,
        spectral_balance_db={},
        chroma_features=chroma,
        timbral_features=timbre,
        combined_features=features
    )


def _build_smooth_features(seed: int, frames: int) -> np.ndarray:
    rng = np.random.RandomState(seed)
    raw = rng.randn(25, frames).astype(np.float32)
    smooth = uniform_filter1d(raw, size=6, axis=1, mode="nearest")
    smooth /= np.maximum(np.linalg.norm(smooth, axis=0, keepdims=True), 1e-9)
    return smooth


def test_find_snippets_empty():
    t1 = build_mock_track(10.0, np.empty((25, 0), dtype=np.float32))
    t2 = build_mock_track(10.0, np.empty((25, 0), dtype=np.float32))
    assert find_snippets(t1, t2) == []


def test_find_snippets_identical_tracks():
    np.random.seed(42)
    frames = 150
    features = np.random.randn(25, frames).astype(np.float32)
    features /= np.linalg.norm(features, axis=0, keepdims=True)

    t1 = build_mock_track(14.0, features, bpm=120.0)
    t2 = build_mock_track(14.0, features, bpm=120.0)

    matches = find_snippets(t1, t2, min_duration=3.0, sim_threshold=0.72, show_progress=False)
    assert len(matches) >= 1
    best_match = matches[0]
    assert pytest.approx(best_match.composite_similarity, abs=0.05) == 1.0
    assert best_match.duration_a >= 10.0
    assert pytest.approx(best_match.speed_ratio, abs=1e-3) == 1.0


def test_find_snippets_resists_bpm_jitter_and_octave_flip():
    hop_sec = 2048 / 22050
    frames = int(60.0 / hop_sec)
    features = _build_smooth_features(7, frames)

    # Identical audio features, but beat_track reported slight jitter or octave error
    t1 = build_mock_track(60.0, features, bpm=120.0)
    t_jitter = build_mock_track(60.0, features, bpm=123.5)
    t_octave = build_mock_track(60.0, features, bpm=60.0)

    matches_jitter = find_snippets(t1, t_jitter, min_duration=3.0, sim_threshold=0.72, show_progress=False)
    assert len(matches_jitter) == 1
    assert matches_jitter[0].speed_ratio == 1.0
    assert matches_jitter[0].duration_a >= 58.0

    matches_octave = find_snippets(t1, t_octave, min_duration=3.0, sim_threshold=0.72, show_progress=False)
    assert len(matches_octave) == 1
    assert matches_octave[0].speed_ratio == 1.0
    assert matches_octave[0].duration_a >= 58.0


def test_find_snippets_true_tempo_scaling_2x():
    hop_sec = 2048 / 22050
    frames_a = int(30.0 / hop_sec)
    feat_a = _build_smooth_features(11, frames_a)
    t1 = build_mock_track(30.0, feat_a, bpm=120.0)

    # Double-speed track: 240 BPM, 15.0s duration, 0.5x frames
    feat_b_fast = resample_feature_matrix(feat_a, 0.5)
    t_fast = build_mock_track(15.0, feat_b_fast, bpm=240.0)

    matches_fast = find_snippets(t1, t_fast, min_duration=3.0, sim_threshold=0.72, show_progress=False)
    assert len(matches_fast) >= 1
    best_fast = matches_fast[0]
    assert pytest.approx(best_fast.speed_ratio, abs=0.02) == 2.0
    assert best_fast.harmonic_similarity >= 0.85
    assert best_fast.timbral_similarity >= 0.85

    sec_a, sec_b, pct_a, pct_b, _, _ = compute_verified_coverage(t1.duration, t_fast.duration, matches_fast)
    assert pct_a >= 95.0
    assert pct_b >= 95.0
    assert pytest.approx(sec_a, abs=1.0) == 30.0
    assert pytest.approx(sec_b, abs=1.0) == 15.0

    # Half-speed track: 60 BPM, 60.0s duration, 2.0x frames
    feat_b_slow = resample_feature_matrix(feat_a, 2.0)
    t_slow = build_mock_track(60.0, feat_b_slow, bpm=60.0)

    matches_slow = find_snippets(t1, t_slow, min_duration=3.0, sim_threshold=0.72, show_progress=False)
    assert len(matches_slow) >= 1
    best_slow = matches_slow[0]
    assert pytest.approx(best_slow.speed_ratio, abs=0.02) == 0.5
    assert best_slow.harmonic_similarity >= 0.85
    assert best_slow.timbral_similarity >= 0.85


def test_find_snippets_unrelated_tracks_no_false_positives():
    rng = np.random.RandomState(99)
    hop_sec = 2048 / 22050
    frames = int(30.0 / hop_sec)

    f1 = rng.randn(25, frames).astype(np.float32)
    f1 /= np.linalg.norm(f1, axis=0, keepdims=True)
    f2 = rng.randn(25, frames).astype(np.float32)
    f2 /= np.linalg.norm(f2, axis=0, keepdims=True)

    t1 = build_mock_track(30.0, f1, bpm=120.0)
    t2 = build_mock_track(30.0, f2, bpm=128.0)

    matches = find_snippets(t1, t2, min_duration=3.0, sim_threshold=0.72, show_progress=False)
    assert matches == []


def test_find_snippets_long_edit_high_coverage():
    np.random.seed(42)
    hop_sec = 2048 / 22050
    core_frames = int(60.0 / hop_sec)
    intro_frames = int(15.0 / hop_sec)

    core_feat = np.random.randn(25, core_frames).astype(np.float32)
    intro_feat = np.random.randn(25, intro_frames).astype(np.float32)

    feat_a = core_feat / np.linalg.norm(core_feat, axis=0, keepdims=True)
    feat_b = np.hstack([intro_feat, core_feat])
    feat_b /= np.linalg.norm(feat_b, axis=0, keepdims=True)

    t1 = build_mock_track(60.0, feat_a, bpm=120.0)
    t2 = build_mock_track(75.0, feat_b, bpm=120.0)

    matches = find_snippets(t1, t2, min_duration=3.0, sim_threshold=0.72, show_progress=False)
    assert len(matches) >= 1

    sec_a, sec_b, pct_a, pct_b, _, _ = compute_verified_coverage(t1.duration, t2.duration, matches)
    assert pct_a >= 95.0
    assert pytest.approx(sec_a, abs=3.0) == 60.0
    assert pytest.approx(sec_b, abs=3.0) == 60.0