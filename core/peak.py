"""
Verified Sample Peak and True Peak calculation engine compliant with ITU-R BS.1770-4.
"""

from concurrent.futures import ThreadPoolExecutor, as_completed
import os
from typing import Callable, Optional, Tuple
import numpy as np
import scipy.signal

from core.constants import (
    BS1770_FILTER_48,
    BS1770_PHASE_0,
    BS1770_PHASE_1,
    BS1770_PHASE_2,
    BS1770_PHASE_3,
)

_BS1770_GAIN_BOUND = float(max(
    np.sum(np.abs(BS1770_PHASE_0)),
    np.sum(np.abs(BS1770_PHASE_1)),
    np.sum(np.abs(BS1770_PHASE_2)),
    np.sum(np.abs(BS1770_PHASE_3)),
)) + 1e-9


def _abs_max_no_alloc(arr: np.ndarray) -> float:
    return max(abs(float(arr.min())), abs(float(arr.max())))


def _eval_chunk_true_peak(
    y_2d: np.ndarray,
    start: int,
    end: int,
    n_samples: int,
    use_4x: bool,
    pad_len: int,
    floor_peak: float
) -> float:
    local_tp = floor_peak
    if not use_4x:
        left_pad = min(start, pad_len)
        right_pad = min(n_samples - end, pad_len)
        chunk = y_2d[:, start - left_pad : end + right_pad].astype(np.float64, copy=False)
        pre_pad = pad_len - left_pad
        post_pad = pad_len - right_pad
        if pre_pad > 0 or post_pad > 0:
            pad_mode = "reflect" if chunk.shape[-1] > 1 else "constant"
            chunk = np.pad(chunk, ((0, 0), (pre_pad, post_pad)), mode=pad_mode)
        y_up = scipy.signal.resample_poly(chunk, 2, 1, axis=-1)
        core_start = pad_len * 2
        core = y_up[:, core_start : core_start + (end - start) * 2]
        if core.size > 0:
            local_tp = max(local_tp, _abs_max_no_alloc(core))
        return local_tp

    sub_size = 8192
    for ch in range(y_2d.shape[0]):
        row = y_2d[ch]
        for s in range(start, end, sub_size):
            e = min(s + sub_size, end)
            left_pad = min(s, pad_len)
            right_pad = min(n_samples - e, pad_len)
            sub = row[s - left_pad : e + right_pad]
            if _abs_max_no_alloc(sub) * _BS1770_GAIN_BOUND <= local_tp:
                continue

            win = sub.astype(np.float64, copy=False)
            pre_pad = pad_len - left_pad
            post_pad = pad_len - right_pad
            if pre_pad > 0 or post_pad > 0:
                pad_mode = "reflect" if win.size > 1 else "constant"
                win = np.pad(win, (pre_pad, post_pad), mode=pad_mode)

            y_up = scipy.signal.upfirdn(BS1770_FILTER_48, win, up=4, down=1)
            core_start = pad_len * 4 + 22
            core = y_up[core_start : core_start + (e - s) * 4]
            if core.size > 0:
                local_tp = max(local_tp, _abs_max_no_alloc(core))
    return local_tp


def compute_peak_and_true_peak(
    y: np.ndarray,
    sr: int,
    progress_callback: Optional[Callable[[int, int], None]] = None
) -> Tuple[float, float]:
    """
    Computes Sample Peak (dBFS linear) and True Peak (dBTP linear).
    Uses ITU-R BS.1770-4 48-tap 4x polyphase FIR filtering with exact group-delay
    alignment (tau = 23.5 samples at 4x rate). For sr > 96k, applies 2x oversampling.
    Supports optional progress callbacks reporting (current_chunk, total_chunks).
    """
    if y.size == 0:
        return 0.0, 0.0

    y_2d = np.atleast_2d(y)
    if not np.all(np.isfinite(y_2d)):
        y_2d = np.nan_to_num(y_2d.astype(np.float64), nan=0.0, posinf=0.0, neginf=0.0)

    sample_peak = _abs_max_no_alloc(y_2d)
    if sample_peak == 0.0:
        if progress_callback is not None:
            progress_callback(1, 1)
        return 0.0, 0.0

    chunk_size = 262144
    pad_len = 32
    n_samples = y_2d.shape[-1]
    true_peak = sample_peak
    total_chunks = max(1, (n_samples + chunk_size - 1) // chunk_size)
    use_4x = sr <= 96000

    if n_samples <= 16384 or total_chunks == 1:
        chunk = y_2d.astype(np.float64, copy=False)
        pad_mode = "reflect" if chunk.shape[-1] > 1 else "constant"
        chunk = np.pad(chunk, ((0, 0), (pad_len, pad_len)), mode=pad_mode)
        if use_4x:
            y_up = scipy.signal.upfirdn(BS1770_FILTER_48, chunk, up=4, down=1, axis=-1)
            core_start = pad_len * 4 + 22
            core = y_up[:, core_start : core_start + n_samples * 4]
        else:
            y_up = scipy.signal.resample_poly(chunk, 2, 1, axis=-1)
            core_start = pad_len * 2
            core = y_up[:, core_start : core_start + n_samples * 2]
        if core.size > 0:
            true_peak = max(true_peak, _abs_max_no_alloc(core))
        if progress_callback is not None:
            progress_callback(1, 1)
        return sample_peak, true_peak

    chunk_specs = []
    for start in range(0, n_samples, chunk_size):
        end = min(start + chunk_size, n_samples)
        c_max = _abs_max_no_alloc(y_2d[:, max(0, start - pad_len) : min(n_samples, end + pad_len)])
        chunk_specs.append((c_max, start, end))

    chunk_specs.sort(key=lambda item: item[0], reverse=True)
    completed = 0

    loud_max, loud_start, loud_end = chunk_specs[0]
    if (not use_4x) or (loud_max * _BS1770_GAIN_BOUND > true_peak):
        true_peak = max(
            true_peak,
            _eval_chunk_true_peak(y_2d, loud_start, loud_end, n_samples, use_4x, pad_len, true_peak)
        )
    completed += 1
    if progress_callback is not None:
        progress_callback(completed, total_chunks)

    active_chunks = []
    for c_max, start, end in chunk_specs[1:]:
        if use_4x and (c_max * _BS1770_GAIN_BOUND <= true_peak):
            completed += 1
            if progress_callback is not None:
                progress_callback(completed, total_chunks)
        else:
            active_chunks.append((start, end))

    if active_chunks:
        max_workers = min(len(active_chunks), os.cpu_count() or 4)
        if max_workers <= 1:
            for start, end in active_chunks:
                true_peak = max(
                    true_peak,
                    _eval_chunk_true_peak(y_2d, start, end, n_samples, use_4x, pad_len, true_peak)
                )
                completed += 1
                if progress_callback is not None:
                    progress_callback(completed, total_chunks)
        else:
            with ThreadPoolExecutor(max_workers=max_workers) as executor:
                futures = [
                    executor.submit(
                        _eval_chunk_true_peak,
                        y_2d, start, end, n_samples, use_4x, pad_len, true_peak
                    )
                    for start, end in active_chunks
                ]
                for fut in as_completed(futures):
                    true_peak = max(true_peak, fut.result())
                    completed += 1
                    if progress_callback is not None:
                        progress_callback(completed, total_chunks)

    return sample_peak, true_peak