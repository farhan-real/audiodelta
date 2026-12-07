"""
Key estimation, 4-band spectral balance, MFCC/chroma extraction, and track analysis pipeline.
"""

from concurrent.futures import ThreadPoolExecutor
import math
from pathlib import Path
import sys
import threading
from typing import Dict, Optional, Tuple
import warnings
import librosa
import numpy as np
import pyloudnorm as pyln
import scipy.signal
import soundfile as sf

_STDOUT_LOCK = threading.Lock()
_WARN_LOCK = threading.Lock()
_CQT_FMIN = float(librosa.note_to_hz("C1"))

from core.constants import (
    ANALYSIS_SR,
    EPS,
    HOP_LENGTH,
    MAJOR_PROFILE,
    MINOR_PROFILE,
    PITCH_NAMES,
)
from core.models import TrackAnalysis
from core.peak import compute_peak_and_true_peak
from core.stereo import evaluate_stereo_field
from core.utils import ProgressBar, suppress_c_stderr


def _bs1770_k_weighting_filters(sr: int) -> Tuple[Tuple[np.ndarray, np.ndarray], Tuple[np.ndarray, np.ndarray]]:
    """
    Computes ITU-R BS.1770-4 bilinear-transformed K-weighting biquad coefficients
    for any sample rate: (high_shelf_(b, a), high_pass_(b, a)).
    """
    # Stage 1: High-shelf filter
    f0_hs = 1681.974450955533
    g_hs = 3.999843853973347
    q_hs = 0.7071752369554196
    vh = 10.0 ** (g_hs / 20.0)
    vb = vh ** 0.4996667741545416
    k_hs = math.tan(math.pi * f0_hs / sr)
    a0_hs = 1.0 + k_hs / q_hs + k_hs * k_hs
    b_hs = np.array([
        (vh + vb * k_hs / q_hs + k_hs * k_hs) / a0_hs,
        2.0 * (k_hs * k_hs - vh) / a0_hs,
        (vh - vb * k_hs / q_hs + k_hs * k_hs) / a0_hs,
    ], dtype=np.float64)
    a_hs = np.array([
        1.0,
        2.0 * (k_hs * k_hs - 1.0) / a0_hs,
        (1.0 - k_hs / q_hs + k_hs * k_hs) / a0_hs,
    ], dtype=np.float64)

    # Stage 2: High-pass filter
    f0_hp = 38.13547087602444
    q_hp = 0.5003270373238773
    k_hp = math.tan(math.pi * f0_hp / sr)
    a0_hp = 1.0 + k_hp / q_hp + k_hp * k_hp
    b_hp = np.array([1.0 / a0_hp, -2.0 / a0_hp, 1.0 / a0_hp], dtype=np.float64)
    a_hp = np.array([
        1.0,
        2.0 * (k_hp * k_hp - 1.0) / a0_hp,
        (1.0 - k_hp / q_hp + k_hp * k_hp) / a0_hp,
    ], dtype=np.float64)

    return (b_hs, a_hs), (b_hp, a_hp)


def compute_lra(audio_for_ln: np.ndarray, sr: int, meter: Optional[pyln.Meter] = None) -> Optional[float]:
    """
    Computes Loudness Range (LRA in LU) per EBU Tech 3342.
    Uses meter.loudness_range() when provided by pyloudnorm (>= 0.2.0), and falls back
    to K-weighted 3.0 s sliding short-term blocks with -70 LUFS / -20 LU gating otherwise.
    """
    if meter is not None and hasattr(meter, "loudness_range"):
        try:
            val = float(meter.loudness_range(audio_for_ln))
            return val if math.isfinite(val) else None
        except Exception:
            return None

    data = np.asarray(audio_for_ln, dtype=np.float64)
    if data.ndim == 1:
        data = data[:, np.newaxis]
    n_samples, n_channels = data.shape
    if n_samples < int(sr * 3.0) or n_channels == 0:
        return None

    filters = getattr(meter, "_filters", None) if meter is not None else None
    if isinstance(filters, dict) and filters:
        sos_rows = []
        can_use_sos = True
        for flt in filters.values():
            if hasattr(flt, "b") and hasattr(flt, "a") and len(flt.b) == 3 and len(flt.a) == 3:
                a0 = float(flt.a[0])
                sos_rows.append([
                    flt.b[0] / a0, flt.b[1] / a0, flt.b[2] / a0,
                    1.0, flt.a[1] / a0, flt.a[2] / a0,
                ])
            else:
                can_use_sos = False
                break
        if can_use_sos and sos_rows:
            filtered = scipy.signal.sosfilt(np.asarray(sos_rows, dtype=np.float64), data, axis=0)
        else:
            filtered = data.copy()
            for flt in filters.values():
                if hasattr(flt, "b") and hasattr(flt, "a"):
                    filtered = scipy.signal.lfilter(flt.b, flt.a, filtered, axis=0)
                elif hasattr(flt, "apply_filter"):
                    for ch in range(n_channels):
                        filtered[:, ch] = flt.apply_filter(filtered[:, ch])
    else:
        (b_hs, a_hs), (b_hp, a_hp) = _bs1770_k_weighting_filters(sr)
        sos = np.array([
            [b_hs[0], b_hs[1], b_hs[2], 1.0, a_hs[1], a_hs[2]],
            [b_hp[0], b_hp[1], b_hp[2], 1.0, a_hp[1], a_hp[2]],
        ], dtype=np.float64)
        filtered = scipy.signal.sosfilt(sos, data, axis=0)

    ch_weights = np.array([1.0, 1.0, 1.0, 1.41, 1.41][:n_channels], dtype=np.float64)
    np.square(filtered, out=filtered)
    weighted_sq = filtered @ ch_weights

    # 3.0 s window stepped every 0.1 s (30 sub-blocks of 0.1 s)
    sub_len = max(1, int(round(0.1 * sr)))
    n_subs = len(weighted_sq) // sub_len
    if n_subs < 30:
        return None

    sub_means = np.mean(weighted_sq[: n_subs * sub_len].reshape(n_subs, sub_len), axis=1)
    kernel = np.ones(30, dtype=np.float64) / 30.0
    block_powers = np.convolve(sub_means, kernel, mode="valid")

    valid_mask = block_powers > 0.0
    if not np.any(valid_mask):
        return None
    block_powers = block_powers[valid_mask]
    block_lufs = -0.691 + 10.0 * np.log10(block_powers)

    abs_mask = block_lufs >= -70.0
    if not np.any(abs_mask):
        return None
    abs_powers = block_powers[abs_mask]
    abs_mean_lufs = -0.691 + 10.0 * np.log10(float(np.mean(abs_powers)))

    rel_mask = block_lufs[abs_mask] >= (abs_mean_lufs - 20.0)
    rel_lufs = block_lufs[abs_mask][rel_mask]
    if rel_lufs.size < 2:
        return None

    lra = float(np.percentile(rel_lufs, 95) - np.percentile(rel_lufs, 10))
    return lra if math.isfinite(lra) else None


def estimate_key(chroma: np.ndarray) -> str:
    """Estimates the musical key using Krumhansl-Schmuckler key profile correlation."""
    if chroma is None or chroma.size == 0 or chroma.ndim != 2 or chroma.shape[1] == 0:
        return "Undetermined"

    mean_chroma = np.mean(chroma, axis=1)
    if np.std(mean_chroma) < EPS or not np.all(np.isfinite(mean_chroma)):
        return "Undetermined"

    scores = []
    for tonic, pitch in enumerate(PITCH_NAMES):
        for mode, profile in [("maj", MAJOR_PROFILE), ("min", MINOR_PROFILE)]:
            rotated = np.roll(profile, tonic)
            corr = np.corrcoef(mean_chroma, rotated)[0, 1]
            scores.append((corr if math.isfinite(corr) else -1.0, f"{pitch} {mode}"))

    if not scores:
        return "Undetermined"
    scores.sort(reverse=True)
    return scores[0][1]


def compute_spectral_balance(y_raw: np.ndarray, sr: int) -> Dict[str, float]:
    """
    Computes four-band relative spectral power distribution using averaged Welch PSD
    across available audio channels. Independent of mono sum phase cancellations.
    """
    n_channels = 1 if y_raw.ndim == 1 else y_raw.shape[0]
    nperseg = min(4096, y_raw.shape[-1])
    if nperseg < 64:
        return {}

    channels_to_read = min(n_channels, 2)
    sig_in = y_raw[:channels_to_read] if y_raw.ndim == 2 else y_raw
    freqs, psd = scipy.signal.welch(
        sig_in.astype(np.float64, copy=False),
        fs=sr,
        window="hann",
        nperseg=nperseg,
        scaling="density",
        axis=-1
    )
    psd_avg = np.mean(psd, axis=0) if psd.ndim == 2 else psd

    bands = {
        "Sub/Bass (20-250 Hz)": (20.0, 250.0),
        "Low-Mid (250-1000 Hz)": (250.0, 1000.0),
        "High-Mid (1-5 kHz)":    (1000.0, 5000.0),
        "Air (5-20 kHz)":        (5000.0, 20000.0),
    }

    powers = {}
    for name, (low, high) in bands.items():
        s_idx = int(np.searchsorted(freqs, low, side="left"))
        e_idx = int(np.searchsorted(freqs, high, side="left"))
        powers[name] = float(np.sum(psd_avg[s_idx:e_idx])) if e_idx > s_idx else EPS

    total = sum(powers.values()) + EPS
    return {k: 10 * math.log10(max(v, EPS) / total) for k, v in powers.items()}


def extract_features(y_mono: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Extracts independent harmonic (chroma) and timbral (CMVN MFCC) features.
    Normalizes each feature group to unit Euclidean length independently before
    applying the calibrated 70/30 weighting.
    """
    if y_mono.size == 0:
        return (
            np.empty((12, 0), dtype=np.float32),
            np.empty((13, 0), dtype=np.float32),
            np.empty((25, 0), dtype=np.float32)
        )

    def _compute_chroma() -> np.ndarray:
        try:
            return librosa.feature.chroma_cqt(
                y=y_mono,
                sr=ANALYSIS_SR,
                hop_length=HOP_LENGTH,
                fmin=_CQT_FMIN,
                n_octaves=7
            )
        except Exception:
            return librosa.feature.chroma_stft(
                y=y_mono,
                sr=ANALYSIS_SR,
                hop_length=HOP_LENGTH
            )

    def _compute_mfcc() -> np.ndarray:
        return librosa.feature.mfcc(
            y=y_mono,
            sr=ANALYSIS_SR,
            n_mfcc=14,
            hop_length=HOP_LENGTH
        )[1:]

    if y_mono.size >= ANALYSIS_SR:
        with ThreadPoolExecutor(max_workers=2) as pool:
            f_chroma = pool.submit(_compute_chroma)
            f_mfcc = pool.submit(_compute_mfcc)
            chroma = f_chroma.result()
            mfcc = f_mfcc.result()
    else:
        chroma = _compute_chroma()
        mfcc = _compute_mfcc()

    n_frames = min(chroma.shape[1], mfcc.shape[1])
    if n_frames == 0:
        return (
            np.empty((12, 0), dtype=np.float32),
            np.empty((13, 0), dtype=np.float32),
            np.empty((25, 0), dtype=np.float32)
        )

    chroma = chroma[:, :n_frames]
    mfcc = mfcc[:, :n_frames]

    chroma_norm = chroma / np.maximum(np.linalg.norm(chroma, axis=0, keepdims=True), EPS)

    mfcc_mean = np.mean(mfcc, axis=1, keepdims=True)
    mfcc_std = np.std(mfcc, axis=1, keepdims=True)
    mfcc_cmvn = (mfcc - mfcc_mean) / np.maximum(mfcc_std, EPS)
    mfcc_norm = mfcc_cmvn / np.maximum(np.linalg.norm(mfcc_cmvn, axis=0, keepdims=True), EPS)

    combined = np.vstack([chroma_norm * 0.70, mfcc_norm * 0.30])
    combined /= np.maximum(np.linalg.norm(combined, axis=0, keepdims=True), EPS)

    return chroma_norm.astype(np.float32), mfcc_norm.astype(np.float32), combined.astype(np.float32)


def _load_audio(path: Path) -> Tuple[np.ndarray, int]:
    try:
        with suppress_c_stderr():
            y_sf, sr = sf.read(str(path), dtype="float32", always_2d=False)
        return (y_sf.T if y_sf.ndim == 2 else y_sf), int(sr)
    except Exception:
        with suppress_c_stderr(), _WARN_LOCK, warnings.catch_warnings():
            warnings.filterwarnings("ignore")
            y_raw, sr = librosa.load(str(path), sr=None, mono=False)
        return y_raw, int(sr)


def _compute_rms_linear(y_raw: np.ndarray) -> float:
    n_total = y_raw.size
    if n_total == 0:
        return 0.0
    flat = y_raw.ravel()
    sum_sq = 0.0
    for i in range(0, n_total, 262144):
        blk = flat[i : i + 262144].astype(np.float64, copy=False)
        sum_sq += float(np.dot(blk, blk))
    return math.sqrt(sum_sq / n_total)


def analyze_track(
    path: Path,
    show_progress: bool = True,
    _show_peak_bar: bool = True
) -> TrackAnalysis:
    """
    Analyzes a complete audio track given its file system path with parallel DSP
    execution and real-time progress updates.
    """
    if not path.exists():
        raise FileNotFoundError(f"File not found: {path}")
    if not path.is_file():
        raise ValueError(f"Path is not a file: {path}")

    track_name = path.name

    def notify_step(step_num: int, message: str) -> None:
        if show_progress:
            with _STDOUT_LOCK:
                sys.stdout.write(f"  [{step_num}/6] {track_name}: {message}\n")
                sys.stdout.flush()

    notify_step(1, "Loading and decoding audio stream...")
    y_raw, sr = _load_audio(path)
    if y_raw.size == 0:
        raise ValueError(f"Empty audio file: {path}")

    duration = y_raw.shape[-1] / sr

    notify_step(2, "Auditing stereo correlation and phase stability...")
    stereo_audit, y_analysis_mono = evaluate_stereo_field(y_raw, sr)

    bar = ProgressBar(total=1, prefix="        Filtering", length=24) if (show_progress and _show_peak_bar) else None

    def peak_cb(current_chunk: int, total_chunks: int) -> None:
        if bar is not None:
            bar.total = total_chunks
            bar.update(current_chunk, f"({current_chunk}/{total_chunks} chunks)")

    def _run_peak_and_rms() -> Tuple[float, float, float]:
        sp_lin, tp_lin = compute_peak_and_true_peak(
            y_raw,
            sr,
            progress_callback=peak_cb if bar is not None else None
        )
        return sp_lin, tp_lin, _compute_rms_linear(y_raw)

    def _run_loudness() -> Tuple[Optional[float], Optional[float]]:
        if y_raw.ndim == 2:
            channels_to_use = min(y_raw.shape[0], 5)
            audio_for_ln = np.ascontiguousarray(y_raw[:channels_to_use].T, dtype=np.float64)
        else:
            audio_for_ln = np.ascontiguousarray(y_analysis_mono, dtype=np.float64)

        meter = pyln.Meter(sr)

        def _calc_lufs() -> Optional[float]:
            try:
                val = float(meter.integrated_loudness(audio_for_ln))
                return val if math.isfinite(val) else None
            except Exception:
                return None

        if audio_for_ln.shape[0] >= sr * 3:
            with ThreadPoolExecutor(max_workers=2) as l_pool:
                f_lufs = l_pool.submit(_calc_lufs)
                f_lra = l_pool.submit(compute_lra, audio_for_ln, sr, meter)
                return f_lufs.result(), f_lra.result()
        return _calc_lufs(), compute_lra(audio_for_ln, sr, meter=meter)

    def _run_features() -> Tuple[float, np.ndarray, np.ndarray, np.ndarray]:
        mono_c = np.ascontiguousarray(y_analysis_mono, dtype=np.float32)
        y_resamp = mono_c if sr == ANALYSIS_SR else librosa.resample(mono_c, orig_sr=sr, target_sr=ANALYSIS_SR)

        def _calc_bpm() -> float:
            try:
                tempo, _ = librosa.beat.beat_track(y=y_resamp, sr=ANALYSIS_SR)
                val = float(np.asarray(tempo).reshape(-1)[0]) if np.size(tempo) else 0.0
                return val if math.isfinite(val) else 0.0
            except Exception:
                return 0.0

        if y_resamp.size >= ANALYSIS_SR:
            with ThreadPoolExecutor(max_workers=2) as f_pool:
                f_bpm = f_pool.submit(_calc_bpm)
                f_ext = f_pool.submit(extract_features, y_resamp)
                est_bpm = f_bpm.result()
                ch_feat, tm_feat, cb_feat = f_ext.result()
        else:
            est_bpm = _calc_bpm()
            ch_feat, tm_feat, cb_feat = extract_features(y_resamp)
        return est_bpm, ch_feat, tm_feat, cb_feat

    notify_step(3, "Calculating ITU-R BS.1770-4 polyphase true peak...")
    if y_raw.shape[-1] >= 16384:
        with ThreadPoolExecutor(max_workers=4) as stage_pool:
            peak_fut = stage_pool.submit(_run_peak_and_rms)
            loud_fut = stage_pool.submit(_run_loudness)
            feat_fut = stage_pool.submit(_run_features)
            spec_fut = stage_pool.submit(compute_spectral_balance, y_raw, sr)

            sample_peak_lin, true_peak_lin, rms_linear = peak_fut.result()
            if bar is not None:
                bar.finish()

            notify_step(4, "Measuring integrated LUFS and loudness range...")
            lufs, lra = loud_fut.result()

            notify_step(5, "Resampling and extracting harmonic/timbral features...")
            bpm, chroma_features, timbral_features, combined_features = feat_fut.result()

            notify_step(6, "Evaluating musical key and 4-band spectral distribution...")
            key_est = estimate_key(chroma_features)
            spectral_balance = spec_fut.result()
    else:
        sample_peak_lin, true_peak_lin, rms_linear = _run_peak_and_rms()
        if bar is not None:
            bar.finish()
        notify_step(4, "Measuring integrated LUFS and loudness range...")
        lufs, lra = _run_loudness()
        notify_step(5, "Resampling and extracting harmonic/timbral features...")
        bpm, chroma_features, timbral_features, combined_features = _run_features()
        notify_step(6, "Evaluating musical key and 4-band spectral distribution...")
        key_est = estimate_key(chroma_features)
        spectral_balance = compute_spectral_balance(y_raw, sr)

    sample_peak_dbfs = 20 * math.log10(max(sample_peak_lin, EPS))
    true_peak_dbtp = 20 * math.log10(max(true_peak_lin, EPS))
    if true_peak_lin <= EPS or rms_linear <= EPS:
        crest_factor = 0.0
    else:
        crest_factor = 20 * math.log10(max(true_peak_lin / rms_linear, EPS))

    return TrackAnalysis(
        path=path,
        duration=duration,
        sample_rate=sr,
        bpm=bpm,
        key=key_est,
        lufs=lufs,
        lra=lra,
        sample_peak_dbfs=sample_peak_dbfs,
        true_peak_dbtp=true_peak_dbtp,
        crest_factor_db=crest_factor,
        stereo=stereo_audit,
        spectral_balance_db=spectral_balance,
        chroma_features=chroma_features,
        timbral_features=timbral_features,
        combined_features=combined_features
    )