"""
Cross-correlation, slope-aware snippet detection, and competitive non-maximum suppression.
"""

from typing import List
import numpy as np
from scipy.ndimage import uniform_filter1d

from core.constants import ANALYSIS_SR, EPS, HOP_LENGTH
from core.models import MatchedSnippet, TrackAnalysis
from core.utils import ProgressBar


def resample_feature_matrix(features: np.ndarray, ratio: float) -> np.ndarray:
    """Resamples feature matrix along the time axis according to ratio."""
    if features.size == 0 or abs(ratio - 1.0) < 0.005:
        return features

    _, n_frames = features.shape
    new_n_frames = max(1, int(round(n_frames * ratio)))
    if n_frames == 1:
        resampled = np.repeat(features, new_n_frames, axis=1).astype(np.float32, copy=False)
    else:
        pos = np.linspace(0.0, float(n_frames - 1), new_n_frames, dtype=np.float64)
        i0 = np.floor(pos).astype(np.intp)
        i1 = np.minimum(i0 + 1, n_frames - 1)
        w = (pos - i0).astype(np.float32)
        resampled = ((1.0 - w) * features[:, i0] + w * features[:, i1]).astype(np.float32, copy=False)

    return resampled / np.maximum(np.linalg.norm(resampled, axis=0, keepdims=True), EPS)


def consolidate_snippets(
    snippets: List[MatchedSnippet],
    tolerance: float = 1.5
) -> List[MatchedSnippet]:
    """
    Consolidates contiguous or adjacent snippet fragments into unified arrangement blocks.
    Merges segments that share timing and diagonal offset continuity in both Song A and Song B.
    """
    if not snippets or len(snippets) <= 1:
        return snippets

    sorted_snips = sorted(snippets, key=lambda s: s.a_start)
    merged: List[MatchedSnippet] = [sorted_snips[0]]

    for current in sorted_snips[1:]:
        prev = merged[-1]
        a_gap = current.a_start - prev.a_end
        b_gap = current.b_start - prev.b_end
        ratio_diff = abs(current.speed_ratio - prev.speed_ratio)
        slope = 1.0 / max(prev.speed_ratio, EPS)
        offset_drift = abs(b_gap - slope * a_gap)

        if (
            abs(a_gap) <= tolerance
            and abs(b_gap) <= tolerance
            and offset_drift <= tolerance
            and ratio_diff < 0.02
        ):
            new_a_end = max(current.a_end, prev.a_end)
            new_b_end = max(current.b_end, prev.b_end)
            total_dur_a = new_a_end - prev.a_start
            total_dur_b = new_b_end - prev.b_start

            w_prev = max(EPS, prev.duration_a)
            w_curr = max(EPS, current.duration_a)
            total_w = w_prev + w_curr

            merged_comp = (prev.composite_similarity * w_prev + current.composite_similarity * w_curr) / total_w
            merged_harm = (prev.harmonic_similarity * w_prev + current.harmonic_similarity * w_curr) / total_w
            merged_timb = (prev.timbral_similarity * w_prev + current.timbral_similarity * w_curr) / total_w

            merged[-1] = MatchedSnippet(
                a_start=prev.a_start,
                a_end=new_a_end,
                b_start=prev.b_start,
                b_end=new_b_end,
                duration_a=total_dur_a,
                duration_b=total_dur_b,
                speed_ratio=prev.speed_ratio,
                composite_similarity=merged_comp,
                harmonic_similarity=merged_harm,
                timbral_similarity=merged_timb
            )
        else:
            merged.append(current)

    return merged


def _scan_diagonals(
    a: TrackAnalysis,
    b: TrackAnalysis,
    speed_ratio: float,
    min_duration: float,
    sim_threshold: float,
    show_progress: bool,
    progress_prefix: str = "  Cross-correlating snippets"
) -> List[MatchedSnippet]:
    """
    Scans feasible similarity matrix diagonals for a given speed ratio (BPM_B / BPM_A)
    and applies competitive non-maximum suppression and contiguous consolidation.
    """
    hop_sec = HOP_LENGTH / ANALYSIS_SR
    min_frames = max(1, int(round(min_duration / hop_sec)))
    smooth_frames = max(1, min(int(round(1.0 / hop_sec)), min_frames))

    if abs(speed_ratio - 1.0) >= 0.005:
        b_combined = resample_feature_matrix(b.combined_features, speed_ratio)
        b_chroma = resample_feature_matrix(b.chroma_features, speed_ratio)
        b_timbral = resample_feature_matrix(b.timbral_features, speed_ratio)
    else:
        speed_ratio = 1.0
        b_combined = b.combined_features
        b_chroma = b.chroma_features
        b_timbral = b.timbral_features

    n_a = a.combined_features.shape[1]
    n_b = b_combined.shape[1]
    if min(n_a, n_b) < min_frames:
        return []

    S = a.combined_features.T @ b_combined
    np.clip(S, 0.0, 1.0, out=S)

    min_diag = -(n_a - min_frames)
    max_diag = n_b - min_frames
    total_diags = (max_diag - min_diag) + 1
    if total_diags <= 0:
        return []

    rows, cols = np.nonzero(S >= sim_threshold)
    if rows.size == 0:
        return []

    diag_offsets = cols - rows
    valid_mask = (diag_offsets >= min_diag) & (diag_offsets <= max_diag)
    if not np.any(valid_mask):
        return []

    diag_counts = np.bincount(diag_offsets[valid_mask] - min_diag, minlength=total_diags)
    min_hits = 1 if min_frames < 2 * smooth_frames else max(1, (min_frames - 2 * smooth_frames) // smooth_frames + 1)
    active_indices = np.flatnonzero(diag_counts >= min_hits)
    n_active = int(active_indices.size)
    if n_active == 0:
        return []

    candidates: List[MatchedSnippet] = []
    bar = ProgressBar(total=total_diags, prefix=progress_prefix, length=24) if show_progress else None

    for pos_idx, idx in enumerate(active_indices):
        if bar is not None and (pos_idx % 25 == 0 or pos_idx == n_active - 1):
            bar.update(int(idx) + 1)

        d = min_diag + int(idx)
        diag = np.diagonal(S, offset=d)
        if diag.size < min_frames:
            continue

        smooth_diag = uniform_filter1d(diag, size=smooth_frames, mode="nearest")
        matched_mask = smooth_diag >= sim_threshold
        if int(np.count_nonzero(matched_mask)) < min_frames:
            continue

        padded = np.empty(matched_mask.size + 2, dtype=np.bool_)
        padded[0] = False
        padded[-1] = False
        padded[1:-1] = matched_mask
        starts = np.flatnonzero(padded[1:] & ~padded[:-1])
        ends = np.flatnonzero(~padded[1:] & padded[:-1])

        for s, e in zip(starts, ends):
            run_len = int(e - s)
            if run_len < min_frames:
                continue

            score = float(np.mean(diag[s:e]))
            if score < sim_threshold:
                continue

            if d >= 0:
                ia_start, ia_end = int(s), int(e)
                ib_start, ib_end = int(s + d), int(e + d)
            else:
                ia_start, ia_end = int(-d + s), int(-d + e)
                ib_start, ib_end = int(s), int(e)

            a_start = min(a.duration, ia_start * hop_sec)
            a_end = min(a.duration, ia_end * hop_sec)
            b_start = min(b.duration, ib_start * hop_sec / speed_ratio)
            b_end = min(b.duration, ib_end * hop_sec / speed_ratio)

            dur_a = a_end - a_start
            dur_b = b_end - b_start

            if dur_a < max(0.5, min_duration - hop_sec) or dur_b < 0.5:
                continue

            a_stop = min(a.chroma_features.shape[1], ia_end)
            b_stop = min(b_chroma.shape[1], ib_end)
            eval_len = min(max(0, a_stop - ia_start), max(0, b_stop - ib_start))

            if eval_len > 0:
                ca = a.chroma_features[:, ia_start : ia_start + eval_len]
                cb = b_chroma[:, ib_start : ib_start + eval_len]
                harm_score = float(np.einsum("ij,ij->", ca, cb) / eval_len)

                ta = a.timbral_features[:, ia_start : ia_start + eval_len]
                tb = b_timbral[:, ib_start : ib_start + eval_len]
                timb_score = float(np.einsum("ij,ij->", ta, tb) / eval_len)
            else:
                harm_score = score
                timb_score = score

            candidates.append(MatchedSnippet(
                a_start=a_start,
                a_end=a_end,
                b_start=b_start,
                b_end=b_end,
                duration_a=dur_a,
                duration_b=dur_b,
                speed_ratio=speed_ratio,
                composite_similarity=score,
                harmonic_similarity=float(np.clip(harm_score, 0.0, 1.0)),
                timbral_similarity=float(np.clip(timb_score, 0.0, 1.0))
            ))

    if bar is not None:
        bar.finish()

    # Sort candidates by structural significance: score * duration
    candidates.sort(key=lambda x: (x.composite_similarity * x.duration_a), reverse=True)
    filtered: List[MatchedSnippet] = []

    # Competitive Non-Maximum Suppression:
    # Suppress redundant shadow crossings unless they represent an extended distinct hook.
    for cand in candidates:
        suppress = False
        cand_slope = 1.0 / max(cand.speed_ratio, EPS)
        cand_c = cand.b_start - cand_slope * cand.a_start

        for kept in filtered:
            kept_slope = 1.0 / max(kept.speed_ratio, EPS)
            kept_c = kept.b_start - kept_slope * kept.a_start
            ov_a = max(0.0, min(cand.a_end, kept.a_end) - max(cand.a_start, kept.a_start))
            ov_b = max(0.0, min(cand.b_end, kept.b_end) - max(cand.b_start, kept.b_start))

            if abs(cand_c - kept_c) <= max(2 * hop_sec, 0.40):
                if ov_a / (min(cand.duration_a, kept.duration_a) + EPS) > 0.35:
                    suppress = True
                    break
            else:
                frac_a = ov_a / (cand.duration_a + EPS)
                frac_b = ov_b / (cand.duration_b + EPS)

                if frac_a > 0.50 and (cand.duration_a < 8.0 or cand.composite_similarity < 0.88):
                    suppress = True
                    break

                if frac_b > 0.50 and (cand.duration_b < 8.0 or cand.composite_similarity < 0.88):
                    suppress = True
                    break

                if (frac_a > 0.70) and (frac_b > 0.70):
                    suppress = True
                    break

        if not suppress:
            filtered.append(cand)

    consolidated = consolidate_snippets(filtered, tolerance=1.5)
    consolidated.sort(key=lambda x: x.a_start)
    return consolidated


def _score_matches(matches: List[MatchedSnippet]) -> float:
    """Computes total confidence-weighted matched duration across non-empty matches."""
    return sum(m.composite_similarity * m.duration_a for m in matches)


def find_snippets(
    a: TrackAnalysis,
    b: TrackAnalysis,
    min_duration: float = 3.0,
    sim_threshold: float = 0.72,
    auto_tempo_scale: bool = True,
    show_progress: bool = True
) -> List[MatchedSnippet]:
    """
    Finds matching shared musical snippets between two analyzed tracks.
    Evaluates native 1.0x alignment first and falls back to tempo-ratio scaling
    only when BPM ratios indicate a valid tempo/half-time/double-time transformation
    that improves overall structural match quality.
    """
    if a.combined_features.size == 0 or b.combined_features.size == 0:
        return []

    matches_unit = _scan_diagonals(
        a, b,
        speed_ratio=1.0,
        min_duration=min_duration,
        sim_threshold=sim_threshold,
        show_progress=show_progress
    )

    candidate_ratio = None
    if auto_tempo_scale and a.bpm > 30.0 and b.bpm > 30.0:
        raw_ratio = b.bpm / a.bpm
        if abs(raw_ratio - 1.0) >= 0.008:
            for target in [1.0, 0.5, 2.0]:
                if abs(raw_ratio - target) < 0.08:
                    candidate_ratio = raw_ratio
                    break

    if candidate_ratio is None:
        return matches_unit

    # Skip rescaling when 1.0x already captures >= 85% of the shorter track strongly
    shorter_dur = min(a.duration, b.duration)
    if shorter_dur > 0.0 and matches_unit:
        unit_cov = sum(m.duration_a for m in matches_unit)
        mean_sim = sum(m.composite_similarity * m.duration_a for m in matches_unit) / max(unit_cov, EPS)
        if (unit_cov / shorter_dur) >= 0.85 and mean_sim >= 0.85:
            return matches_unit

    matches_scaled = _scan_diagonals(
        a, b,
        speed_ratio=candidate_ratio,
        min_duration=min_duration,
        sim_threshold=sim_threshold,
        show_progress=show_progress,
        progress_prefix="  Cross-correlating (tempo)"
    )

    if _score_matches(matches_scaled) > _score_matches(matches_unit) * 1.05:
        return matches_scaled
    return matches_unit