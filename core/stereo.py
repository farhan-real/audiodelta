"""
Stereo phase correlation, Mid/Side ratio, and mono fold-down compatibility audit.
"""

import math
from typing import List, Tuple
import numpy as np

from core.constants import EPS
from core.models import StereoAudit


def _compute_block_correlations(
    left: np.ndarray,
    right: np.ndarray,
    win_size: int,
    block_batch: int = 512
) -> Tuple[float, int, int]:
    """
    Computes sliding correlation statistics over non-overlapping blocks of size win_size
    in bounded memory batches. Returns (min_corr, neg_count, active_count).
    """
    n_blocks = len(left) // win_size
    if n_blocks == 0:
        return 1.0, 0, 0

    usable = n_blocks * win_size
    l_blocks = left[:usable].reshape(n_blocks, win_size)
    r_blocks = right[:usable].reshape(n_blocks, win_size)

    min_corr = 1.0
    neg_count = 0
    active_count = 0

    for start in range(0, n_blocks, block_batch):
        lb = l_blocks[start : start + block_batch]
        rb = r_blocks[start : start + block_batch]

        p_l = np.einsum("ij,ij->i", lb, lb)
        p_r = np.einsum("ij,ij->i", rb, rb)
        active = ((p_l / win_size) > 1e-6) & ((p_r / win_size) > 1e-6)

        if np.any(active):
            cross = np.einsum("ij,ij->i", lb[active], rb[active])
            denom = np.sqrt(p_l[active] * p_r[active]) + EPS
            corrs = np.clip(cross / denom, -1.0, 1.0)
            min_corr = min(min_corr, float(np.min(corrs)))
            neg_count += int(np.count_nonzero(corrs < 0.0))
            active_count += int(corrs.size)

    return min_corr, neg_count, active_count


def evaluate_stereo_field(y_raw: np.ndarray, sr: int) -> Tuple[StereoAudit, np.ndarray]:
    """
    Computes global correlation, windowed sliding correlation, mono fold-down power loss,
    and returns a safe mono signal for feature extraction.
    """
    n_channels = 1 if y_raw.ndim == 1 else y_raw.shape[0]

    if n_channels == 1:
        mono_signal = (y_raw if y_raw.ndim == 1 else y_raw[0]).astype(np.float32)
        audit = StereoAudit(
            channel_count=1,
            channel_layout_desc="Mono (1 ch)",
            global_correlation=1.0,
            min_window_correlation=1.0,
            pct_negative_windows=0.0,
            mono_loss_db=0.0,
            mid_side_ratio_db=-99.9,
            mono_fallback_used=False
        )
        return audit, mono_signal

    layout_desc = "Stereo (2 ch)" if n_channels == 2 else f"Multichannel ({n_channels} ch, Front L/R audited)"

    left = y_raw[0].astype(np.float64, copy=False)
    right = y_raw[1].astype(np.float64, copy=False)
    n_samples = left.shape[-1]

    sum_ll = float(np.dot(left, left))
    sum_rr = float(np.dot(right, right))
    e_left = sum_ll / n_samples
    e_right = sum_rr / n_samples

    if e_left < 1e-12 and e_right < 1e-12:
        audit = StereoAudit(n_channels, layout_desc, 1.0, 1.0, 0.0, 0.0, -99.9, False)
        return audit, left.astype(np.float32)

    sum_lr = float(np.dot(left, right))
    denom = (math.sqrt(sum_ll) * math.sqrt(sum_rr)) + EPS
    global_corr = float(np.clip(sum_lr / denom, -1.0, 1.0))

    e_lr = sum_lr / n_samples
    e_mid = max(0.0, (e_left + e_right + 2.0 * e_lr) * 0.25)
    e_side = max(0.0, (e_left + e_right - 2.0 * e_lr) * 0.25)
    e_stereo_avg = (e_left + e_right) * 0.5

    ms_ratio = float(10 * math.log10(max(e_side, EPS) / max(e_mid, EPS)))
    mono_loss = float(10 * math.log10(max(e_mid, EPS) / max(e_stereo_avg, EPS)))

    # Vectorized 100 ms sliding window correlation with 50% overlap
    win_size = max(512, int(sr * 0.100))
    if win_size % 2 != 0:
        win_size += 1
    hop = win_size // 2

    if n_samples >= win_size:
        min0, neg0, act0 = _compute_block_correlations(left, right, win_size)
        min1, neg1, act1 = _compute_block_correlations(left[hop:], right[hop:], win_size)

        total_active = act0 + act1
        if total_active > 0:
            active_mins: List[float] = []
            if act0 > 0:
                active_mins.append(min0)
            if act1 > 0:
                active_mins.append(min1)
            min_win_corr = float(min(active_mins))
            pct_negative = float(((neg0 + neg1) / total_active) * 100.0)
        else:
            min_win_corr = global_corr
            pct_negative = 0.0
    else:
        min_win_corr = global_corr
        pct_negative = 0.0

    # Protected mono downmix for feature extraction
    if e_mid < 0.01 * (max(e_left, e_right) + EPS):
        y_mono = (left if e_left >= e_right else right).astype(np.float32)
        fallback_used = True
    else:
        y_mono = ((left + right) * 0.5).astype(np.float32)
        fallback_used = False

    audit = StereoAudit(
        channel_count=n_channels,
        channel_layout_desc=layout_desc,
        global_correlation=global_corr,
        min_window_correlation=min_win_corr,
        pct_negative_windows=pct_negative,
        mono_loss_db=mono_loss,
        mid_side_ratio_db=ms_ratio,
        mono_fallback_used=fallback_used
    )
    return audit, y_mono