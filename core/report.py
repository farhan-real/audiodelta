"""
Dual-mode console reporting for audiodelta supporting simple/precise wording,
vibrant ANSI terminal coloring for numbers and metrics, and Material 3 Expressive
interactive HTML report generation.
"""

import html
import math
from pathlib import Path
from typing import List, Optional, Tuple
import webbrowser

from core.constants import EPS
from core.coverage import compute_verified_coverage
from core.models import MatchedSnippet, TrackAnalysis
from core.utils import (
    Colors,
    ansi_ljust,
    c_corr,
    c_delta,
    c_num,
    c_pct,
    c_peak,
    colorize,
    fmt_time,
)


def _format_key_simple(key: str) -> str:
    if key == "Undetermined":
        return "Unknown"
    return key.replace("maj", "Major").replace("min", "Minor")


def _fmt_opt(val: Optional[float], unit: str) -> str:
    if val is None:
        return "N/A"
    return f"{val:.1f} {unit}"


def print_track_card(
    label: str,
    t: TrackAnalysis,
    mode: str = "precise",
    use_color: bool = True
) -> None:
    """Prints a structured summary card for a single analyzed track with vibrant metric coloring."""
    tag_color = Colors.BOLD_CYAN if label == "SONG A" else Colors.BOLD_MAGENTA
    tag = colorize(f"[{label}]", tag_color, use_color)
    name_str = colorize(t.path.name, Colors.BOLD_WHITE, use_color)

    if mode == "simple":
        print(f"\n{tag} {name_str}")
        t_str = f"{fmt_time(t.duration)} ({t.duration:.1f}s)"
        print(f"  Length:          {colorize(t_str, Colors.BOLD_YELLOW, use_color)}")
        ch_desc = "Mono (1 channel)" if t.stereo.channel_count == 1 else f"Stereo ({t.stereo.channel_count} channels)"
        print(f"  Channels:        {colorize(ch_desc, Colors.WHITE, use_color)}")
        print(f"  Tempo:           {c_num(f'{t.bpm:.1f}', Colors.BOLD_YELLOW, use_color)} {colorize('BPM', Colors.DIM, use_color)}")
        print(f"  Key:             {colorize(_format_key_simple(t.key), Colors.BOLD_CYAN, use_color)}")

        lufs_str = f"{c_num(f'{t.lufs:.1f}', Colors.BOLD_YELLOW, use_color)} {colorize('LUFS', Colors.DIM, use_color)}" if t.lufs is not None else colorize("N/A", Colors.DIM, use_color)
        lra_str = f"{c_num(f'{t.lra:.1f}', Colors.BOLD_YELLOW, use_color)} {colorize('LU', Colors.DIM, use_color)}" if t.lra is not None else colorize("N/A", Colors.DIM, use_color)
        print(f"  Loudness:        {lufs_str}")
        print(f"  Dynamic Range:   {lra_str}")
        print(f"  Punch:           {c_num(f'{t.crest_factor_db:.1f}', Colors.BOLD_YELLOW, use_color)} {colorize('dB crest', Colors.DIM, use_color)}")

        sp_col = c_peak(t.sample_peak_dbfs, f"{t.sample_peak_dbfs:.2f} dB", use_color)
        tp_col = c_peak(t.true_peak_dbtp, f"{t.true_peak_dbtp:.2f} dB", use_color)
        print(f"  Peak Level:      {sp_col} (true peak: {tp_col})")

        st = t.stereo
        corr_col = c_corr(st.global_correlation, f"{st.global_correlation:+.2f}", use_color)
        worst_col = c_corr(st.min_window_correlation, f"{st.min_window_correlation:+.2f}", use_color)
        print(f"  Stereo Field:    {corr_col} correlation (worst dip: {worst_col})")

        inv_color = Colors.BOLD_GREEN if st.pct_negative_windows == 0.0 else (Colors.BOLD_YELLOW if st.pct_negative_windows < 10.0 else Colors.BOLD_RED)
        inv_str = colorize(f"{st.pct_negative_windows:.1f}% out-of-phase", inv_color, use_color)
        print(f"  Phase Health:    {inv_str}")

        drop_col = Colors.BOLD_GREEN if st.mono_loss_db > -0.5 else (Colors.BOLD_YELLOW if st.mono_loss_db > -2.0 else Colors.BOLD_RED)
        print(f"  Mono Drop:       {colorize(f'{st.mono_loss_db:.2f} dB', drop_col, use_color)} loss")
        ms_str = "Center only" if st.mid_side_ratio_db <= -90.0 else f"{st.mid_side_ratio_db:.1f} dB"
        print(f"  Side vs Center:  {c_num(ms_str, Colors.BOLD_YELLOW, use_color)}")

        if t.spectral_balance_db:
            print(f"  {colorize('Frequency Energy:', Colors.CYAN, use_color)}")
            band_map = {
                "Sub/Bass (20-250 Hz)": "Bass (20-250 Hz)",
                "Low-Mid (250-1000 Hz)": "Lows (250-1000 Hz)",
                "High-Mid (1-5 kHz)": "Highs (1-5 kHz)",
                "Air (5-20 kHz)": "Air (5-20 kHz)"
            }
            for k, v in t.spectral_balance_db.items():
                b_name = band_map.get(k, k)
                print(f"    * {colorize(f'{b_name:<20}', Colors.WHITE, use_color)}: {c_num(f'{v:.1f} dB', Colors.BOLD_YELLOW, use_color)}")
    else:
        print(f"\n{tag} {name_str}")
        t_str = f"{fmt_time(t.duration)} ({t.duration:.2f} s)"
        print(f"  Duration:         {colorize(t_str, Colors.BOLD_YELLOW, use_color)}")
        print(f"  Channel Format:   {colorize(t.stereo.channel_layout_desc, Colors.WHITE, use_color)}")
        print(f"  Estimated BPM:    {c_num(f'{t.bpm:.1f}', Colors.BOLD_YELLOW, use_color)}")
        print(f"  Estimated Key:    {colorize(t.key, Colors.BOLD_CYAN, use_color)}")

        lufs_str = f"{c_num(f'{t.lufs:.1f}', Colors.BOLD_YELLOW, use_color)} {colorize('LUFS', Colors.DIM, use_color)}" if t.lufs is not None else colorize("N/A", Colors.DIM, use_color)
        lra_str = f"{c_num(f'{t.lra:.1f}', Colors.BOLD_YELLOW, use_color)} {colorize('LU', Colors.DIM, use_color)}" if t.lra is not None else colorize("N/A", Colors.DIM, use_color)
        print(f"  Loudness (LUFS):  {ansi_ljust(lufs_str, 18)} | LRA: {lra_str}")

        sp_col = c_peak(t.sample_peak_dbfs, f"{t.sample_peak_dbfs:.2f} dBFS", use_color)
        tp_col = c_peak(t.true_peak_dbtp, f"{t.true_peak_dbtp:.2f} dBTP", use_color)
        print(f"  Sample Peak:      {ansi_ljust(sp_col, 18)} | True Peak: {tp_col}")
        print(f"  Dynamic Punch:    {c_num(f'{t.crest_factor_db:.2f} dB', Colors.BOLD_YELLOW, use_color)} {colorize('Crest Factor (True Peak / RMS)', Colors.DIM, use_color)}")

        st = t.stereo
        ms_str = "Mono" if st.mid_side_ratio_db <= -90.0 else f"{st.mid_side_ratio_db:.1f} dB"
        corr_col = c_corr(st.global_correlation, f"{st.global_correlation:+.2f}", use_color)
        print(f"  Stereo Field:     Global Corr: {corr_col} | M/S Energy Ratio: {c_num(ms_str, Colors.BOLD_YELLOW, use_color)}")

        worst_col = c_corr(st.min_window_correlation, f"{st.min_window_correlation:+.2f}", use_color)
        inv_color = Colors.BOLD_GREEN if st.pct_negative_windows == 0.0 else (Colors.BOLD_YELLOW if st.pct_negative_windows < 10.0 else Colors.BOLD_RED)
        inv_str = colorize(f"{st.pct_negative_windows:.1f}%", inv_color, use_color)
        print(f"  Phase Stability:  Min Window:  {worst_col} | Negative Windows: {inv_str}")

        if st.mono_loss_db < -0.2:
            print(f"  Mono Fold-Down:   {c_num(f'{st.mono_loss_db:.2f} dB', Colors.BOLD_YELLOW, use_color)} Power Loss upon mono sum")
        if st.mono_fallback_used:
            notice = colorize("  [NOTICE] Severe out-of-phase mono cancellation; isolated channel was used for feature extraction.", Colors.BOLD_YELLOW, use_color)
            print(notice)

        if t.spectral_balance_db:
            print(f"  {colorize('4-Band Relative Power:', Colors.CYAN, use_color)}")
            for k, v in t.spectral_balance_db.items():
                print(f"    * {colorize(f'{k:<24}', Colors.WHITE, use_color)}: {c_num(f'{v:.1f} dB', Colors.BOLD_YELLOW, use_color)}")


def print_mix_deltas(
    a: TrackAnalysis,
    b: TrackAnalysis,
    mode: str = "precise",
    use_color: bool = True
) -> None:
    """Prints comparative mix deltas between Song A and Song B with rich metric color highlights."""
    rule = colorize("=" * 65, Colors.CYAN, use_color)

    if mode == "simple":
        print(f"\n{rule}")
        print(colorize("MIX COMPARISON (Song B vs. Song A)", Colors.BOLD_CYAN, use_color))
        print(rule)

        if a.lufs is not None and b.lufs is not None:
            delta_lufs = b.lufs - a.lufs
            if delta_lufs > 0.2:
                direction = colorize("Louder", Colors.BOLD_GREEN, use_color)
                d_str = c_num(f"{delta_lufs:+.1f} LU", Colors.BOLD_GREEN, use_color)
            elif delta_lufs < -0.2:
                direction = colorize("Quieter", Colors.BOLD_YELLOW, use_color)
                d_str = c_num(f"{delta_lufs:+.1f} LU", Colors.BOLD_YELLOW, use_color)
            else:
                direction = colorize("Matched", Colors.DIM, use_color)
                d_str = c_num(f"{delta_lufs:+.1f} LU", Colors.DIM, use_color)
            print(f"  Loudness:        {d_str} ({direction})")
        else:
            print("  Loudness:        N/A")

        if a.lra is not None and b.lra is not None:
            delta_lra = b.lra - a.lra
            spread = colorize("More dynamic", Colors.BOLD_GREEN, use_color) if delta_lra > 0.5 else (colorize("Tighter", Colors.BOLD_YELLOW, use_color) if delta_lra < -0.5 else colorize("Consistent", Colors.DIM, use_color))
            print(f"  Dynamic Range:   {c_delta(delta_lra, 'LU', enabled=use_color)} ({spread})")

        delta_crest = b.crest_factor_db - a.crest_factor_db
        crest_tag = colorize("Punchier", Colors.BOLD_GREEN, use_color) if delta_crest > 0.5 else (colorize("More compressed", Colors.BOLD_YELLOW, use_color) if delta_crest < -0.5 else colorize("Preserved", Colors.DIM, use_color))
        print(f"  Punch:           {c_delta(delta_crest, 'dB', enabled=use_color)} ({crest_tag})")

        delta_sample = b.sample_peak_dbfs - a.sample_peak_dbfs
        delta_true = b.true_peak_dbtp - a.true_peak_dbtp
        sp_sub = c_peak(b.sample_peak_dbfs, f"{b.sample_peak_dbfs:.2f} dB sample peak", use_color)
        tp_sub = c_peak(b.true_peak_dbtp, f"{b.true_peak_dbtp:.2f} dB inter-sample", use_color)
        print(f"  Peak Level:      {c_delta(delta_sample, 'dB', positive_good=False, enabled=use_color)} ({sp_sub})")
        print(f"  True Peak:       {c_delta(delta_true, 'dB', positive_good=False, enabled=use_color)} ({tp_sub})")

        st_b = b.stereo
        corr_b = c_corr(st_b.global_correlation, f"{st_b.global_correlation:+.2f}", use_color)
        worst_b = c_corr(st_b.min_window_correlation, f"{st_b.min_window_correlation:+.2f} worst", use_color)
        print(f"  Stereo Field:    {corr_b} correlation ({worst_b})")

        inv_color = Colors.BOLD_GREEN if st_b.pct_negative_windows == 0.0 else (Colors.BOLD_YELLOW if st_b.pct_negative_windows < 10.0 else Colors.BOLD_RED)
        print(f"  Phase Health:    {colorize(f'{st_b.pct_negative_windows:.1f}% out-of-phase', inv_color, use_color)}")

        drop_col = Colors.BOLD_GREEN if st_b.mono_loss_db > -0.5 else (Colors.BOLD_YELLOW if st_b.mono_loss_db > -2.0 else Colors.BOLD_RED)
        print(f"  Mono Drop:       {colorize(f'{st_b.mono_loss_db:.2f} dB', drop_col, use_color)} in mono")

        if a.stereo.mid_side_ratio_db > -90.0 and st_b.mid_side_ratio_db > -90.0:
            delta_ms = st_b.mid_side_ratio_db - a.stereo.mid_side_ratio_db
            w_dir = colorize("Wider", Colors.BOLD_CYAN, use_color) if delta_ms > 0.5 else (colorize("Narrower", Colors.BOLD_YELLOW, use_color) if delta_ms < -0.5 else colorize("Unchanged", Colors.DIM, use_color))
            print(f"  Stereo Image:    {c_num(f'{delta_ms:+.1f} dB', Colors.BOLD_CYAN, use_color)} side energy ({w_dir})")

        if a.spectral_balance_db and b.spectral_balance_db:
            print(f"  {colorize('Frequency Shifts:', Colors.CYAN, use_color)}")
            band_map = {
                "Sub/Bass (20-250 Hz)": "Bass",
                "Low-Mid (250-1000 Hz)": "Lows",
                "High-Mid (1-5 kHz)": "Highs",
                "Air (5-20 kHz)": "Air"
            }
            for band_name in a.spectral_balance_db:
                if band_name in b.spectral_balance_db:
                    delta_p = b.spectral_balance_db[band_name] - a.spectral_balance_db[band_name]
                    if delta_p > 0.5:
                        status = colorize("Boosted", Colors.BOLD_GREEN, use_color)
                        d_col = Colors.BOLD_GREEN
                    elif delta_p < -0.5:
                        status = colorize("Cut", Colors.BOLD_YELLOW, use_color)
                        d_col = Colors.BOLD_YELLOW
                    else:
                        status = colorize("Same", Colors.DIM, use_color)
                        d_col = Colors.DIM
                    short_name = band_map.get(band_name, band_name)
                    print(f"    * {colorize(f'{short_name:<16}', Colors.WHITE, use_color)}: {c_num(f'{delta_p:+.1f} dB', d_col, use_color)} ({status})")
    else:
        print(f"\n{rule}")
        print(colorize("MIX AND MASTERING AUDIT (Song B vs. Song A)", Colors.BOLD_CYAN, use_color))
        print(rule)

        if a.lufs is not None and b.lufs is not None:
            delta_lufs = b.lufs - a.lufs
            if delta_lufs > 0.2:
                indicator = colorize("Louder", Colors.BOLD_GREEN, use_color)
                d_str = c_num(f"{delta_lufs:+.1f} LU", Colors.BOLD_GREEN, use_color)
            elif delta_lufs < -0.2:
                indicator = colorize("Quieter", Colors.BOLD_YELLOW, use_color)
                d_str = c_num(f"{delta_lufs:+.1f} LU", Colors.BOLD_YELLOW, use_color)
            else:
                indicator = colorize("Matched loudness", Colors.DIM, use_color)
                d_str = c_num(f"{delta_lufs:+.1f} LU", Colors.DIM, use_color)
            print(f"  Loudness:         Song B is {d_str} ({indicator})")
        else:
            print("  Loudness:         N/A (LUFS not available)")

        if a.lra is not None and b.lra is not None:
            delta_lra = b.lra - a.lra
            indicator = colorize("More dynamic variation", Colors.BOLD_GREEN, use_color) if delta_lra > 0.5 else (colorize("More compressed", Colors.BOLD_YELLOW, use_color) if delta_lra < -0.5 else colorize("Consistent range", Colors.DIM, use_color))
            print(f"  Loudness Range:   Song B is {c_delta(delta_lra, 'LU', enabled=use_color)} ({indicator})")

        delta_crest = b.crest_factor_db - a.crest_factor_db
        crest_indicator = colorize("More dynamic punch", Colors.BOLD_GREEN, use_color) if delta_crest > 0.5 else (colorize("More limited/compressed", Colors.BOLD_YELLOW, use_color) if delta_crest < -0.5 else colorize("Preserved dynamics", Colors.DIM, use_color))
        print(f"  Dynamic Punch:    {c_delta(delta_crest, 'dB', enabled=use_color)} Crest Factor ({crest_indicator})")

        delta_sample = b.sample_peak_dbfs - a.sample_peak_dbfs
        delta_true = b.true_peak_dbtp - a.true_peak_dbtp
        sp_col = c_peak(b.sample_peak_dbfs, f"{b.sample_peak_dbfs:.2f} dBFS", use_color)
        d_sp_col = c_delta(delta_sample, "dBFS", positive_good=False, enabled=use_color)
        print(f"  Sample Peak:      Song B is {sp_col} (Delta: {d_sp_col})")
        if b.sample_peak_dbfs > 0.0:
            print(colorize("  [ALERT] Decoded audio file contains floating-point samples exceeding 0.0 dBFS.", Colors.BOLD_RED, use_color))

        tp_col = c_peak(b.true_peak_dbtp, f"{b.true_peak_dbtp:.2f} dBTP", use_color)
        d_tp_col = c_delta(delta_true, "dBTP", positive_good=False, enabled=use_color)
        print(f"  True Peak:        Song B is {tp_col} (Delta: {d_tp_col})")
        if b.true_peak_dbtp > 0.0 and b.sample_peak_dbfs <= 0.0:
            print(colorize("  [WARNING] Inter-sample true-peak overshoot detected (> 0.0 dBTP). Risk of DAC/lossy clipping.", Colors.BOLD_YELLOW, use_color))
        elif -1.0 < b.true_peak_dbtp <= 0.0:
            print(colorize("  [NOTICE] True peak exceeds standard streaming ceiling (-1.0 dBTP target margin).", Colors.BOLD_CYAN, use_color))

        st_b = b.stereo
        corr_b = c_corr(st_b.global_correlation, f"{st_b.global_correlation:+.2f}", use_color)
        worst_b = c_corr(st_b.min_window_correlation, f"{st_b.min_window_correlation:+.2f}", use_color)
        print(f"\n  Stereo Correlation: {corr_b} (Worst Window: {worst_b})")

        if st_b.pct_negative_windows > 15.0:
            print(colorize(f"  [CRITICAL] Severe mono cancellation: {st_b.pct_negative_windows:.1f}% of active windows have negative correlation.", Colors.BOLD_RED, use_color))
        elif st_b.pct_negative_windows > 5.0:
            print(colorize(f"  [WARNING] Out-of-phase material: {st_b.pct_negative_windows:.1f}% negative correlation windows.", Colors.BOLD_YELLOW, use_color))

        if st_b.mono_loss_db < -3.0:
            print(colorize(f"  [WARNING] Severe mono fold-down attenuation: {st_b.mono_loss_db:.1f} dB loss when collapsed to mono.", Colors.BOLD_YELLOW, use_color))

        if a.stereo.mid_side_ratio_db > -90.0 and st_b.mid_side_ratio_db > -90.0:
            delta_ms = st_b.mid_side_ratio_db - a.stereo.mid_side_ratio_db
            width_indicator = colorize("Wider", Colors.BOLD_CYAN, use_color) if delta_ms > 0.5 else (colorize("Narrower", Colors.BOLD_YELLOW, use_color) if delta_ms < -0.5 else colorize("Unchanged", Colors.DIM, use_color))
            print(f"  Stereo Width:     Side/Mid energy changed by {c_num(f'{delta_ms:+.1f} dB', Colors.BOLD_CYAN, use_color)} ({width_indicator})")

        if a.spectral_balance_db and b.spectral_balance_db:
            print(f"\n  {colorize('4-Band Spectral Balance Shift (Relative Share):', Colors.CYAN, use_color)}")
            for band_name in a.spectral_balance_db:
                if band_name in b.spectral_balance_db:
                    delta_p = b.spectral_balance_db[band_name] - a.spectral_balance_db[band_name]
                    if delta_p > 0.5:
                        indicator = colorize("Boosted", Colors.BOLD_GREEN, use_color)
                        d_col = Colors.BOLD_GREEN
                    elif delta_p < -0.5:
                        indicator = colorize("Cut", Colors.BOLD_YELLOW, use_color)
                        d_col = Colors.BOLD_YELLOW
                    else:
                        indicator = colorize("Even", Colors.DIM, use_color)
                        d_col = Colors.DIM
                    print(f"    * {colorize(f'{band_name:<24}', Colors.WHITE, use_color)}: {c_num(f'{delta_p:+.1f} dB', d_col, use_color)} [{indicator}]")


def print_snippet_report(
    a: TrackAnalysis,
    b: TrackAnalysis,
    matches: List[MatchedSnippet],
    mode: str = "precise",
    use_color: bool = True
) -> None:
    """Prints snippet match list and arrangement breakdown with complete color highlights."""
    rule = colorize("=" * 65, Colors.CYAN, use_color)
    subrule = colorize("-" * 65, Colors.CYAN, use_color)
    header_shared = "SHARED SECTIONS" if mode == "simple" else "SHARED SNIPPETS AND SAMPLES"

    print(f"\n{rule}")
    print(colorize(header_shared, Colors.BOLD_CYAN, use_color))
    print(rule)

    if not matches:
        print("  No shared musical snippets detected above threshold.")
    else:
        if mode == "simple":
            hdr = f"{'Song A':<18}{'Song B':<18}{'Length':<10}{'Match':<11}{'Melody':<10}{'Tone'}"
        else:
            hdr = f"{'Song A Location':<18}{'Song B Location':<18}{'Duration':<10}{'Composite':<11}{'Harmonic':<10}{'Timbral'}"
        print(colorize(hdr, Colors.BOLD_WHITE, use_color))
        print(colorize("-" * 75, Colors.DIM, use_color))

        for m in matches:
            loc_a = colorize(f"{fmt_time(m.a_start)}-{fmt_time(m.a_end)}", Colors.CYAN, use_color)
            loc_b = colorize(f"{fmt_time(m.b_start)}-{fmt_time(m.b_end)}", Colors.MAGENTA, use_color)
            dur = c_num(f"{m.duration_a:.1f} s", Colors.BOLD_YELLOW, use_color)
            comp_str = c_pct(m.composite_similarity * 100, use_color)
            harm_str = c_pct(m.harmonic_similarity * 100, use_color)
            timb_str = c_num(f"{m.timbral_similarity * 100:.1f}%", Colors.WHITE, use_color)

            print(
                f"{ansi_ljust(loc_a, 18)}"
                f"{ansi_ljust(loc_b, 18)}"
                f"{ansi_ljust(dur, 10)}"
                f"{ansi_ljust(comp_str, 11)}"
                f"{ansi_ljust(harm_str, 10)}"
                f"{timb_str}"
            )

    sec_a, sec_b, pct_a, pct_b, gaps_a, gaps_b = compute_verified_coverage(a.duration, b.duration, matches)

    if mode == "simple":
        header_audit = "ARRANGEMENT BREAKDOWN"
        print(f"\n{subrule}")
        print(colorize(header_audit, Colors.BOLD_CYAN, use_color))
        print(subrule)
        sec_a_col = c_num(f"{sec_a:.1f} s", Colors.BOLD_YELLOW, use_color)
        pct_a_col = c_pct(pct_a, use_color)
        sec_b_col = c_num(f"{sec_b:.1f} s", Colors.BOLD_YELLOW, use_color)
        pct_b_col = c_pct(pct_b, use_color)
        print(f"  Song A in Song B:  {sec_a_col} ({pct_a_col} of Song A)")
        print(f"  Song B in Song A:  {sec_b_col} ({pct_b_col} of Song B)")

        if gaps_a and (not matches or pct_a < 99.0):
            cut_label = colorize("Cut from Song A (missing in Song B):", Colors.BOLD_YELLOW, use_color)
            print(f"\n  {cut_label}")
            for s, e in gaps_a:
                bullet = colorize("*", Colors.YELLOW, use_color)
                t_range = colorize(f"{fmt_time(s)} - {fmt_time(e)}", Colors.BOLD_YELLOW, use_color)
                d_str = colorize(f"({e - s:.1f} s)", Colors.DIM, use_color)
                print(f"     {bullet} {t_range} {d_str}")

        if gaps_b and (not matches or pct_b < 99.0):
            added_label = colorize("New in Song B (added / extended):", Colors.BOLD_GREEN, use_color)
            print(f"\n  {added_label}")
            for s, e in gaps_b:
                bullet = colorize("*", Colors.GREEN, use_color)
                t_range = colorize(f"{fmt_time(s)} - {fmt_time(e)}", Colors.BOLD_GREEN, use_color)
                d_str = colorize(f"({e - s:.1f} s)", Colors.DIM, use_color)
                print(f"     {bullet} {t_range} {d_str}")
    else:
        header_audit = "STRUCTURAL EDIT AUDIT (Verified Bipartite Allocation)"
        print(f"\n{subrule}")
        print(colorize(header_audit, Colors.BOLD_CYAN, use_color))
        print(subrule)
        sec_a_col = c_num(f"{sec_a:.1f} s", Colors.BOLD_YELLOW, use_color)
        pct_a_col = c_pct(pct_a, use_color)
        sec_b_col = c_num(f"{sec_b:.1f} s", Colors.BOLD_YELLOW, use_color)
        pct_b_col = c_pct(pct_b, use_color)
        print(f"  Song A in Song B (shared duration):  {sec_a_col} ({pct_a_col})")
        print(f"  Song B in Song A (shared duration):  {sec_b_col} ({pct_b_col})")

        if gaps_a and (not matches or pct_a < 99.0):
            cut_label = colorize("[CUT] Unique to Song A (absent in Song B):", Colors.BOLD_YELLOW, use_color)
            print(f"\n  {cut_label}")
            for s, e in gaps_a:
                bullet = colorize("*", Colors.YELLOW, use_color)
                t_range = colorize(f"{fmt_time(s)} - {fmt_time(e)}", Colors.BOLD_YELLOW, use_color)
                d_str = colorize(f"({e - s:.1f} s)", Colors.DIM, use_color)
                print(f"     {bullet} {t_range} {d_str}")

        if gaps_b and (not matches or pct_b < 99.0):
            added_label = colorize("[ADDED] Unique to Song B (new / extended material):", Colors.BOLD_GREEN, use_color)
            print(f"\n  {added_label}")
            for s, e in gaps_b:
                bullet = colorize("*", Colors.GREEN, use_color)
                t_range = colorize(f"{fmt_time(s)} - {fmt_time(e)}", Colors.BOLD_GREEN, use_color)
                d_str = colorize(f"({e - s:.1f} s)", Colors.DIM, use_color)
                print(f"     {bullet} {t_range} {d_str}")


def _peak_chip_class(val: float) -> str:
    if val > 0.0:
        return "chip-error"
    if val > -1.0:
        return "chip-warn"
    return "chip-ok"


def _peak_status_label(val: float) -> str:
    if val > 0.0:
        return "Clipping"
    if val > -1.0:
        return "Hot Ceiling"
    return "Safe Margin"


def _corr_chip_class(val: float) -> str:
    if val >= 0.75:
        return "chip-ok"
    if val >= 0.20:
        return "chip-warn"
    return "chip-error"


def _wavy_linear_svg(pct: float, active_stroke: str, track_stroke: str) -> str:
    """
    Renders a Material 3 Expressive WavyLinearProgressIndicator SVG path:
    sinusoidal active segment + stop gap + rounded flat remainder track + end stop dot.
    """
    clamped = max(0.0, min(100.0, pct))
    w = 340.0
    pad = 5.0
    usable = w - 2.0 * pad
    active_end = pad + usable * (clamped / 100.0)

    parts = ["<svg class='m3-wavy-linear' viewBox='0 0 340 20' preserveAspectRatio='none' aria-hidden='true'>"]
    if clamped < 99.2:
        track_start = pad if clamped <= 0.5 else min(w - pad - 4.0, active_end + 8.0)
        if track_start < w - pad:
            parts.append(
                f"<line x1='{track_start:.1f}' y1='10' x2='{w - pad:.1f}' y2='10' "
                f"stroke='{track_stroke}' stroke-width='4' stroke-linecap='round'/>"
            )
        parts.append(
            f"<circle cx='{w - pad:.1f}' cy='10' r='2.4' fill='{active_stroke}'/>"
        )

    if clamped > 0.5:
        pts: List[str] = []
        n_steps = max(2, int((active_end - pad) / 2.2))
        for i in range(n_steps + 1):
            x = pad + (active_end - pad) * (i / n_steps)
            y = 10.0 + 3.8 * math.sin((x - pad) * 0.30)
            cmd = "M" if i == 0 else "L"
            pts.append(f"{cmd}{x:.1f} {y:.1f}")
        parts.append(
            f"<path d=\"{' '.join(pts)}\" fill='none' stroke='{active_stroke}' "
            "stroke-width='4.2' stroke-linecap='round' stroke-linejoin='round'/>"
        )
    parts.append("</svg>")
    return "".join(parts)


def _wavy_circular_svg(pct: float) -> str:
    """
    Renders a Material 3 Expressive WavyCircularProgressIndicator SVG ring.
    """
    clamped = max(0.0, min(100.0, pct))
    cx, cy = 60.0, 60.0
    parts = ["<svg class='m3-wavy-ring' viewBox='0 0 120 120' aria-hidden='true'>"]
    parts.append(
        "<circle cx='60' cy='60' r='46' fill='none' stroke='var(--md-surf-highest)' stroke-width='7'/>"
    )
    if clamped > 0.5:
        n_steps = max(12, int(round(140 * (clamped / 100.0))))
        max_angle = 2.0 * math.pi * (clamped / 100.0)
        pts: List[str] = []
        for i in range(n_steps + 1):
            theta = max_angle * (i / n_steps)
            r = 46.0 + 2.4 * math.sin(10.0 * theta)
            x = cx + r * math.cos(theta - math.pi / 2.0)
            y = cy + r * math.sin(theta - math.pi / 2.0)
            cmd = "M" if i == 0 else "L"
            pts.append(f"{cmd}{x:.1f} {y:.1f}")
        parts.append(
            f"<path d=\"{' '.join(pts)}\" fill='none' stroke='var(--md-primary)' "
            "stroke-width='6.5' stroke-linecap='round' stroke-linejoin='round'/>"
        )
    parts.append("</svg>")
    return "".join(parts)


def _scallop_badge_svg(fill_var: str) -> str:
    """
    Renders a 10-scallop Material 3 Expressive 'Cookie' decorative shape SVG.
    """
    cx, cy = 32.0, 32.0
    pts: List[str] = []
    steps = 96
    for i in range(steps):
        theta = (2.0 * math.pi * i) / steps
        r = 26.5 + 3.2 * math.cos(10.0 * theta)
        x = cx + r * math.cos(theta)
        y = cy + r * math.sin(theta)
        pts.append(f"{'M' if i == 0 else 'L'}{x:.2f} {y:.2f}")
    pts.append("Z")
    return (
        "<svg class='m3-cookie-shape' viewBox='0 0 64 64' aria-hidden='true'>"
        f"<path d=\"{' '.join(pts)}\" fill='{fill_var}'/>"
        "</svg>"
    )


def _clover_shape_svg(fill_var: str, cls: str = "m3-clover-bg") -> str:
    """
    Renders a 4-lobed Material 3 Expressive Clover/Burst decorative backdrop SVG.
    """
    cx, cy = 32.0, 32.0
    pts: List[str] = []
    steps = 72
    for i in range(steps):
        theta = (2.0 * math.pi * i) / steps
        r = 24.0 + 5.2 * math.cos(4.0 * theta)
        x = cx + r * math.cos(theta)
        y = cy + r * math.sin(theta)
        pts.append(f"{'M' if i == 0 else 'L'}{x:.2f} {y:.2f}")
    pts.append("Z")
    return (
        f"<svg class='{cls}' viewBox='0 0 64 64' aria-hidden='true'>"
        f"<path d=\"{' '.join(pts)}\" fill='{fill_var}'/>"
        "</svg>"
    )


def _render_lufs_meter(lufs: Optional[float], role_cls: str) -> str:
    """Renders an interactive visual LUFS loudness scale meter (-30 to 0 LUFS)."""
    target_pct = ((-14.0 + 30.0) / 30.0) * 100.0
    zone_left = ((-16.0 + 30.0) / 30.0) * 100.0
    zone_width = ((-13.0 - (-16.0)) / 30.0) * 100.0
    if lufs is None:
        return (
            "<div class='m3-lufs-meter is-empty'>"
            "<div class='lufs-scale-head'>"
            "<span class='lufs-head-title'>Loudness Scale <span class='lufs-ref-pill'>Streaming ref -14</span></span>"
            "<span class='m3-status-pill chip-neutral'>N/A</span>"
            "</div>"
            "<div class='lufs-track'>"
            f"<div class='lufs-zone' style='left:{zone_left:.2f}%;width:{zone_width:.2f}%' title='Streaming sweet spot (-16 to -13 LUFS)'></div>"
            f"<div class='lufs-target' style='left:{target_pct:.2f}%' title='Streaming reference (-14.0 LUFS)'></div>"
            "</div>"
            "<div class='lufs-scale-ticks mono'><span>&larr; Quieter (-30)</span><span class='tick-mid' style='left:53.33%'>-14</span><span>(0) Louder &rarr;</span></div>"
            "</div>"
        )

    diff = lufs - (-14.0)
    if lufs > -10.0:
        level_lbl = "Very loud"
        pill_cls = "chip-warn"
    elif lufs > -13.5:
        level_lbl = "Loud"
        pill_cls = "chip-ok"
    elif lufs >= -15.5:
        level_lbl = "Streaming ideal"
        pill_cls = "chip-ok"
    elif lufs >= -20.0:
        level_lbl = "Quiet"
        pill_cls = "chip-neutral"
    else:
        level_lbl = "Very quiet"
        pill_cls = "chip-warn"

    if abs(diff) <= 0.3:
        rel_txt = "at ref"
    elif diff > 0.0:
        rel_txt = f"{diff:.1f} LU louder"
    else:
        rel_txt = f"{abs(diff):.1f} LU quieter"

    fill_pct = max(2.0, min(98.5, ((lufs + 30.0) / 30.0) * 100.0))
    fill_var = "var(--md-primary)" if role_cls == "role-a" else "var(--md-tertiary)"
    return (
        "<div class='m3-lufs-meter'>"
        "<div class='lufs-scale-head'>"
        "<span class='lufs-head-title'>Loudness Scale <span class='lufs-ref-pill' title='Typical streaming playback level (Spotify/YouTube ~ -14 LUFS)'>Streaming ref -14</span></span>"
        f"<span class='m3-status-pill {pill_cls}'>{level_lbl} &bull; {rel_txt}</span>"
        "</div>"
        "<div class='lufs-track' role='img' "
        f"aria-label='Loudness {lufs:.1f} LUFS, {level_lbl}, {rel_txt} than -14 LUFS reference'>"
        f"<div class='lufs-zone' style='left:{zone_left:.2f}%;width:{zone_width:.2f}%' title='Streaming sweet spot (-16 to -13 LUFS)'></div>"
        f"<div class='lufs-fill' style='width:{fill_pct:.2f}%;background:{fill_var}'></div>"
        f"<div class='lufs-target' style='left:{target_pct:.2f}%' title='Streaming reference (-14.0 LUFS)'></div>"
        f"<div class='lufs-thumb' style='left:{fill_pct:.2f}%;border-color:{fill_var}'></div>"
        "</div>"
        "<div class='lufs-scale-ticks mono'><span>&larr; Quieter (-30)</span><span class='tick-mid' style='left:53.33%'>-14</span><span>(0) Louder &rarr;</span></div>"
        "</div>"
    )


def _render_mini_spectral_strip(t: TrackAnalysis) -> str:
    """Renders a 4-band proportional stacked energy bar and horizontal breakdown inside a track card."""
    if not t.spectral_balance_db:
        return ""
    band_meta = {
        "Sub/Bass (20-250 Hz)": ("Bass", "20-250 Hz", "var(--md-primary)"),
        "Low-Mid (250-1000 Hz)": ("Low-Mid", "250-1k Hz", "var(--md-tertiary)"),
        "High-Mid (1-5 kHz)": ("High-Mid", "1-5 kHz", "var(--md-ok)"),
        "Air (5-20 kHz)": ("Air", "5-20 kHz", "var(--md-warn)"),
    }
    items = list(t.spectral_balance_db.items())
    raw_shares = [10.0 ** (v / 10.0) for _, v in items]
    total_share = sum(raw_shares) or EPS

    stacked_segs: List[str] = []
    rows: List[str] = []
    for idx, (k, v) in enumerate(items):
        pct = max(0.0, min(100.0, (raw_shares[idx] / total_share) * 100.0))
        short_lbl, freq_lbl, color_var = band_meta.get(k, (k, "", "var(--md-primary)"))
        safe_lbl = html.escape(short_lbl)
        safe_freq = html.escape(freq_lbl)
        tip = f"{short_lbl} ({freq_lbl}): {pct:.1f}% ({v:.1f} dB)" if freq_lbl else f"{short_lbl}: {pct:.1f}% ({v:.1f} dB)"
        stacked_segs.append(
            f"<div class='spec-stack-seg' style='flex:{max(pct, 1.5):.2f} 1 0;background:{color_var}' "
            f"title='{html.escape(tip)}'></div>"
        )
        pct_txt = f"{pct:.1f}%" if pct < 10.0 else f"{pct:.0f}%"
        freq_span = f" <span class='spec-band-freq'>{safe_freq}</span>" if safe_freq else ""
        rows.append(
            "<div class='spec-band-item'>"
            "<div class='spec-band-top'>"
            f"<span class='spec-band-name'><span class='spec-band-dot' style='background:{color_var}'></span>{safe_lbl}{freq_span}</span>"
            f"<span class='spec-band-val mono'>{pct_txt} <span class='seg-muted'>({v:.1f} dB)</span></span>"
            "</div>"
            f"<div class='spec-band-track'><div class='spec-band-fill' style='width:{min(100.0, max(2.0, pct)):.1f}%;background:{color_var}'></div></div>"
            "</div>"
        )
    return (
        "<div class='mini-spec-card'>"
        "<div class='mini-spec-head'><span>Frequency Energy Share</span><span class='seg-muted'>% of total power (dB rel.)</span></div>"
        f"<div class='spec-stack-bar' role='img' aria-label='4-band frequency energy distribution'>{''.join(stacked_segs)}</div>"
        f"<div class='spec-band-grid'>{''.join(rows)}</div>"
        "</div>"
    )


def _render_html_track_card(label: str, tag_char: str, t: TrackAnalysis, mode: str, role_cls: str) -> str:
    safe_name = html.escape(t.path.name)
    safe_layout = html.escape(t.stereo.channel_layout_desc)
    key_str = html.escape(_format_key_simple(t.key) if mode == "simple" else t.key)
    lufs_val = html.escape(_fmt_opt(t.lufs, "LUFS"))
    lra_val = html.escape(_fmt_opt(t.lra, "LU"))
    st = t.stereo
    ms_str = "Center only" if st.mid_side_ratio_db <= -90.0 else f"{st.mid_side_ratio_db:.1f} dB"

    dur_lbl = "Length" if mode == "simple" else "Duration"
    dur_sub = f"{t.duration:.1f}s" if mode == "simple" else f"{t.duration:.2f} s"
    lra_lbl = "Dynamic Range" if mode == "simple" else "Loudness Range"
    punch_lbl = "Punch" if mode == "simple" else "Crest Factor"
    punch_val = f"{t.crest_factor_db:.1f} dB" if mode == "simple" else f"{t.crest_factor_db:.2f} dB"
    sp_txt = f"{t.sample_peak_dbfs:.2f} {'dB' if mode == 'simple' else 'dBFS'}"
    tp_txt = f"{t.true_peak_dbtp:.2f} {'dB' if mode == 'simple' else 'dBTP'}"
    tp_chip = _peak_chip_class(t.true_peak_dbtp)
    corr_chip = _corr_chip_class(st.global_correlation)
    drop_chip = "chip-ok" if st.mono_loss_db > -0.5 else ("chip-warn" if st.mono_loss_db > -2.0 else "chip-error")

    lufs_meter_html = _render_lufs_meter(t.lufs, role_cls)
    mini_spec_html = _render_mini_spectral_strip(t)

    return "\n".join([
        f"      <article class='m3-card track-card {role_cls}'>",
        "        <div class='track-head'>",
        f"          <div class='m3-shape-avatar {role_cls}-avatar'><span>{html.escape(tag_char)}</span></div>",
        "          <div class='track-head-text'>",
        f"            <span class='track-role-kicker'>{html.escape(label)}</span>",
        f"            <h3 class='track-name' title='{safe_name}'>{safe_name}</h3>",
        "          </div>",
        f"          <span class='m3-chip'>{safe_layout}</span>",
        "        </div>",
        f"        <div class='hero-stat-container {role_cls}-hero'>",
        "          <div class='hero-stat-col'>",
        "            <span class='hero-stat-kicker'>Integrated Loudness</span>",
        f"            <span class='hero-stat-num'>{lufs_val}</span>",
        f"            <span class='hero-stat-sub'>{lra_lbl}: {lra_val}</span>",
        "          </div>",
        "          <div class='hero-stat-col hero-stat-right'>",
        "            <span class='hero-stat-kicker'>True Peak</span>",
        f"            <span class='m3-status-pill {tp_chip}'>{tp_txt}</span>",
        f"            <span class='hero-stat-sub'>Sample: {sp_txt}</span>",
        "          </div>",
        "        </div>",
        f"        {lufs_meter_html}",
        "        <div class='m3-seg-list'>",
        "          <div class='m3-seg-item'>",
        f"            <span class='seg-k'>{dur_lbl}</span>",
        f"            <span class='seg-v mono'>{fmt_time(t.duration)} <span class='seg-muted'>({dur_sub} &bull; {t.sample_rate / 1000:.1f} kHz)</span></span>",
        "          </div>",
        "          <div class='m3-seg-item'>",
        "            <span class='seg-k'>Tempo &amp; Key</span>",
        f"            <span class='seg-v mono'>{t.bpm:.1f} BPM <span class='seg-muted'>&bull; {key_str}</span></span>",
        "          </div>",
        "          <div class='m3-seg-item'>",
        f"            <span class='seg-k'>{punch_lbl}</span>",
        f"            <span class='seg-v mono'>{punch_val} <span class='seg-muted'>(True Peak / RMS)</span></span>",
        "          </div>",
        "          <div class='m3-seg-item'>",
        "            <span class='seg-k'>Stereo &amp; Phase</span>",
        f"            <span class='seg-v'><span class='m3-status-pill {corr_chip}'>{st.global_correlation:+.2f}</span> <span class='seg-muted mono'>Min {st.min_window_correlation:+.2f} &bull; Neg {st.pct_negative_windows:.1f}% &bull; M/S {ms_str}</span></span>",
        "          </div>",
        "          <div class='m3-seg-item'>",
        "            <span class='seg-k'>Mono Compatibility</span>",
        f"            <span class='seg-v'><span class='m3-status-pill {drop_chip}'>{st.mono_loss_db:.2f} dB</span> <span class='seg-muted'>fold-down loss</span></span>",
        "          </div>",
        "        </div>",
        f"        {mini_spec_html}",
        "      </article>",
    ])


def _render_timeline_segments(
    track_label: str,
    duration: float,
    shared_intervals: List[Tuple[float, float]],
    gap_intervals: List[Tuple[float, float]],
    gap_class: str,
    gap_label: str
) -> str:
    """Renders proportional interactive rounded Material 3 timeline segments for a track lane."""
    safe_dur = max(duration, EPS)
    segments: List[Tuple[float, float, str, str]] = []
    for s, e in shared_intervals:
        cs, ce = max(0.0, s), min(duration, e)
        if ce > cs:
            segments.append((cs, ce, "seg-shared", "Shared Audio"))
    for s, e in gap_intervals:
        cs, ce = max(0.0, s), min(duration, e)
        if ce > cs:
            segments.append((cs, ce, gap_class, gap_label))

    segments.sort(key=lambda item: item[0])
    parts: List[str] = []
    for s, e, cls, kind in segments:
        left_pct = (s / safe_dur) * 100.0
        width_pct = max(0.9, ((e - s) / safe_dur) * 100.0)
        if left_pct + width_pct > 100.0:
            width_pct = max(0.0, 100.0 - left_pct)
        t_range = f"{fmt_time(s)} - {fmt_time(e)}"
        t_dur = f"{e - s:.1f} s"
        tip = f"{kind}: {t_range} ({t_dur})"
        parts.append(
            f"<div class='timeline-seg {cls}' tabindex='0' role='button' "
            f"style='left:{left_pct:.3f}%;width:{width_pct:.3f}%' "
            f"data-track='{html.escape(track_label)}' "
            f"data-kind='{html.escape(kind)}' "
            f"data-range='{html.escape(t_range)}' "
            f"data-dur='{html.escape(t_dur)}' "
            f"data-cls='{cls}' "
            f"title='{html.escape(tip)}' aria-label='{html.escape(tip)}'></div>"
        )
    return "".join(parts)


def generate_html_report(
    a: TrackAnalysis,
    b: TrackAnalysis,
    matches: List[MatchedSnippet],
    output_path: Path,
    mode: str = "precise",
    auto_open: bool = False
) -> None:
    """
    Generates an authentic Material 3 Expressive interactive HTML comparison report
    with adaptive Navigation Rail / Bottom Dock, canonical M3 tonal surfaces, dynamic
    palette seeds, connected button groups, segmented grouped lists, wavy SVG progress
    indicators, interactive timelines, responsive mobile card-tables, and clickable accordions.
    """
    sec_a, sec_b, pct_a, pct_b, gaps_a, gaps_b = compute_verified_coverage(a.duration, b.duration, matches)
    safe_a_name = html.escape(a.path.name)
    safe_b_name = html.escape(b.path.name)

    if a.lufs is not None and b.lufs is not None:
        lufs_diff = b.lufs - a.lufs
        lufs_delta = f"{lufs_diff:+.1f} LU"
        if lufs_diff > 0.2:
            lufs_hint = "Louder"
            lufs_delta_badge = f"<span class='m3-status-pill chip-ok'>Louder</span>"
        elif lufs_diff < -0.2:
            lufs_hint = "Quieter"
            lufs_delta_badge = f"<span class='m3-status-pill chip-warn'>Quieter</span>"
        else:
            lufs_hint = "Matched"
            lufs_delta_badge = "<span class='m3-status-pill chip-neutral'>Matched</span>"
        lufs_delta_cell = f"{html.escape(lufs_delta)} {lufs_delta_badge}"
    else:
        lufs_delta = "N/A"
        lufs_hint = "Unavailable"
        lufs_delta_cell = "N/A"

    lra_delta = f"{b.lra - a.lra:+.1f} LU" if (a.lra is not None and b.lra is not None) else "N/A"
    crest_delta = f"{b.crest_factor_db - a.crest_factor_db:+.1f} dB"
    sp_delta = f"{b.sample_peak_dbfs - a.sample_peak_dbfs:+.2f} dB"
    tp_delta = f"{b.true_peak_dbtp - a.true_peak_dbtp:+.2f} dB"
    corr_delta = f"{b.stereo.global_correlation - a.stereo.global_correlation:+.2f}"

    if a.stereo.mid_side_ratio_db > -90.0 and b.stereo.mid_side_ratio_db > -90.0:
        ms_a_txt = f"{a.stereo.mid_side_ratio_db:.1f} dB"
        ms_b_txt = f"{b.stereo.mid_side_ratio_db:.1f} dB"
        ms_delta = f"{b.stereo.mid_side_ratio_db - a.stereo.mid_side_ratio_db:+.1f} dB"
    else:
        ms_a_txt = "Center only" if a.stereo.mid_side_ratio_db <= -90.0 else f"{a.stereo.mid_side_ratio_db:.1f} dB"
        ms_b_txt = "Center only" if b.stereo.mid_side_ratio_db <= -90.0 else f"{b.stereo.mid_side_ratio_db:.1f} dB"
        ms_delta = "N/A"

    mix_title = "Mix Comparison (Click to collapse/expand)" if mode == "simple" else "Mix and Mastering Audit (Click to collapse/expand)"
    hero_headline = "Audio Mix &amp; Arrangement Report" if mode == "simple" else "Mastering &amp; Structural Delta"

    shared_a = [(m.a_start, m.a_end) for m in matches]
    shared_b = [(m.b_start, m.b_end) for m in matches]
    timeline_a_html = _render_timeline_segments("Song A", a.duration, shared_a, gaps_a, "seg-cut", "Cut from Song A")
    timeline_b_html = _render_timeline_segments("Song B", b.duration, shared_b, gaps_b, "seg-added", "New in Song B")

    wavy_a_svg = _wavy_linear_svg(pct_a, "var(--md-primary)", "var(--md-surf-highest)")
    wavy_b_svg = _wavy_linear_svg(pct_b, "var(--md-tertiary)", "var(--md-surf-highest)")
    hero_ring_svg = _wavy_circular_svg(pct_a)
    cookie_svg = _scallop_badge_svg("var(--md-primary-cont)")
    clover_primary_svg = _clover_shape_svg("var(--md-primary-cont)")
    clover_tertiary_svg = _clover_shape_svg("var(--md-tertiary-cont)")

    tp_b_cls = _peak_chip_class(b.true_peak_dbtp)
    tp_b_lbl = _peak_status_label(b.true_peak_dbtp)
    corr_b_cls = _corr_chip_class(b.stereo.global_correlation)
    key_match_txt = "Key Matched" if a.key == b.key else f"{a.key} \u2192 {b.key}"
    if mode == "simple":
        key_match_txt = "Key Matched" if a.key == b.key else f"{_format_key_simple(a.key)} \u2192 {_format_key_simple(b.key)}"

    dur_diff = b.duration - a.duration
    dur_delta_txt = f"{dur_diff:+.1f}s" if abs(dur_diff) >= 0.05 else "Same length"
    sr_txt = f"{a.sample_rate / 1000:.0f} kHz" if a.sample_rate == b.sample_rate else f"{a.sample_rate / 1000:.0f}\u2192{b.sample_rate / 1000:.0f} kHz"

    chevron_mask = (
        "url(\"data:image/svg+xml,%3Csvg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 24 24' "
        "fill='none' stroke='black' stroke-width='2.7' stroke-linecap='round' stroke-linejoin='round'%3E"
        "%3Cpolyline points='6 9 12 15 18 9'/%3E%3C/svg%3E\")"
    )

    col_range = "Dynamic Range" if mode == "simple" else "Loudness Range"
    col_punch = "Punch" if mode == "simple" else "Crest Factor"
    col_ms = "Side vs Center" if mode == "simple" else "M/S Energy Ratio"

    html_lines = [
        "<!DOCTYPE html>",
        "<html lang='en' data-theme='dark' data-seed='violet'>",
        "<head>",
        "  <meta charset='utf-8'>",
        "  <meta name='viewport' content='width=device-width, initial-scale=1.0'>",
        f"  <title>audiodelta: {safe_a_name} vs {safe_b_name}</title>",
        "  <link rel='preconnect' href='https://fonts.googleapis.com'>",
        "  <link rel='preconnect' href='https://fonts.gstatic.com' crossorigin>",
        "  <link href='https://fonts.googleapis.com/css2?family=JetBrains+Mono:wght@500;700;800&family=Plus+Jakarta+Sans:wght@500;600;700;800&display=swap' rel='stylesheet'>",
        "  <style>",
        "    :root {",
        "      --md-spring-fast: cubic-bezier(0.38, 1.45, 0.28, 1.00);",
        "      --md-spring-default: cubic-bezier(0.34, 1.25, 0.24, 1.00);",
        "      --md-spring-slow: cubic-bezier(0.28, 1.12, 0.22, 1.00);",
        "      --md-effects: cubic-bezier(0.20, 0.00, 0.00, 1.00);",
        "      --md-shape-xs: 4px;",
        "      --md-shape-sm: 8px;",
        "      --md-shape-md: 12px;",
        "      --md-shape-lg: 16px;",
        "      --md-shape-xl: 28px;",
        "      --md-shape-xxl: 34px;",
        "      --md-shape-full: 9999px;",
        "      --font-sans: 'Plus Jakarta Sans', 'Roboto Flex', 'Segoe UI Variable', system-ui, -apple-system, sans-serif;",
        "      --font-mono: 'JetBrains Mono', 'Cascadia Code', ui-monospace, SFMono-Regular, monospace;",
        "    }",
        "    [data-theme='dark'] {",
        "      --md-bg: #141218;",
        "      --md-surf-lowest: #0f0d13;",
        "      --md-surf-low: #1d1b20;",
        "      --md-surf: #211f26;",
        "      --md-surf-high: #2b2930;",
        "      --md-surf-highest: #36343b;",
        "      --md-text: #e6e0e9;",
        "      --md-text-muted: #cac4d0;",
        "      --md-outline: #938f99;",
        "      --md-outline-var: #49454f;",
        "      --md-inv-surf: #e6e0e9;",
        "      --md-inv-on-surf: #322f35;",
        "      --md-ok: #7be0b5;",
        "      --md-ok-cont: #0b4a33;",
        "      --md-warn: #ffd57e;",
        "      --md-warn-cont: #563b06;",
        "      --md-err: #ffb4ab;",
        "      --md-err-cont: #690005;",
        "      --md-elev-1: 0 2px 10px rgba(0, 0, 0, 0.28);",
        "      --md-elev-2: 0 8px 26px rgba(0, 0, 0, 0.40);",
        "    }",
        "    [data-theme='light'] {",
        "      --md-bg: #fef7ff;",
        "      --md-surf-lowest: #ffffff;",
        "      --md-surf-low: #f7f2fa;",
        "      --md-surf: #f3edf7;",
        "      --md-surf-high: #ece6f0;",
        "      --md-surf-highest: #e6e0e9;",
        "      --md-text: #1d1b20;",
        "      --md-text-muted: #49454f;",
        "      --md-outline: #79747e;",
        "      --md-outline-var: #cac4d0;",
        "      --md-inv-surf: #322f35;",
        "      --md-inv-on-surf: #f5eff7;",
        "      --md-ok: #046c4e;",
        "      --md-ok-cont: #c5f7df;",
        "      --md-warn: #7d4e00;",
        "      --md-warn-cont: #ffdea6;",
        "      --md-err: #b3261e;",
        "      --md-err-cont: #ffdad6;",
        "      --md-elev-1: 0 2px 10px rgba(29, 27, 32, 0.06);",
        "      --md-elev-2: 0 10px 26px rgba(29, 27, 32, 0.12);",
        "    }",
        "    [data-theme='dark'][data-seed='violet'] {",
        "      --md-primary: #d0bcff; --md-on-primary: #381e72;",
        "      --md-primary-cont: #4f378b; --md-on-primary-cont: #eaddff;",
        "      --md-secondary-cont: #4a4458; --md-on-secondary-cont: #e8def8;",
        "      --md-tertiary: #efb8c8; --md-tertiary-cont: #633b48; --md-on-tertiary-cont: #ffd8e4;",
        "    }",
        "    [data-theme='light'][data-seed='violet'] {",
        "      --md-primary: #6750a4; --md-on-primary: #ffffff;",
        "      --md-primary-cont: #eaddff; --md-on-primary-cont: #21005d;",
        "      --md-secondary-cont: #e8def8; --md-on-secondary-cont: #1d192b;",
        "      --md-tertiary: #7d5260; --md-tertiary-cont: #ffd8e4; --md-on-tertiary-cont: #31111d;",
        "    }",
        "    [data-theme='dark'][data-seed='cobalt'] {",
        "      --md-primary: #adc6ff; --md-on-primary: #0f2f60;",
        "      --md-primary-cont: #2b4678; --md-on-primary-cont: #d8e2ff;",
        "      --md-secondary-cont: #3f4759; --md-on-secondary-cont: #dbe2f9;",
        "      --md-tertiary: #debcdf; --md-tertiary-cont: #573e5b; --md-on-tertiary-cont: #fbd7fc;",
        "    }",
        "    [data-theme='light'][data-seed='cobalt'] {",
        "      --md-primary: #435e91; --md-on-primary: #ffffff;",
        "      --md-primary-cont: #d8e2ff; --md-on-primary-cont: #001a41;",
        "      --md-secondary-cont: #dbe2f9; --md-on-secondary-cont: #141b2c;",
        "      --md-tertiary: #715573; --md-tertiary-cont: #fbd7fc; --md-on-tertiary-cont: #29132d;",
        "    }",
        "    [data-theme='dark'][data-seed='sage'] {",
        "      --md-primary: #8bd8b1; --md-on-primary: #003824;",
        "      --md-primary-cont: #005136; --md-on-primary-cont: #a7f4cc;",
        "      --md-secondary-cont: #364b3f; --md-on-secondary-cont: #cfe9d9;",
        "      --md-tertiary: #a5cce0; --md-tertiary-cont: #244c5b; --md-on-tertiary-cont: #c1e8fd;",
        "    }",
        "    [data-theme='light'][data-seed='sage'] {",
        "      --md-primary: #1a6b4b; --md-on-primary: #ffffff;",
        "      --md-primary-cont: #a7f4cc; --md-on-primary-cont: #002114;",
        "      --md-secondary-cont: #cfe9d9; --md-on-secondary-cont: #092016;",
        "      --md-tertiary: #3d6374; --md-tertiary-cont: #c1e8fd; --md-on-tertiary-cont: #001f2a;",
        "    }",
        "    [data-theme='dark'][data-seed='coral'] {",
        "      --md-primary: #ffb5a0; --md-on-primary: #5f1506;",
        "      --md-primary-cont: #7d2c19; --md-on-primary-cont: #ffdbd1;",
        "      --md-secondary-cont: #5d3f37; --md-on-secondary-cont: #ffdad2;",
        "      --md-tertiary: #dec48c; --md-tertiary-cont: #564419; --md-on-tertiary-cont: #fbe0a6;",
        "    }",
        "    [data-theme='light'][data-seed='coral'] {",
        "      --md-primary: #9c422c; --md-on-primary: #ffffff;",
        "      --md-primary-cont: #ffdbd1; --md-on-primary-cont: #3b0800;",
        "      --md-secondary-cont: #ffdad2; --md-on-secondary-cont: #2c150f;",
        "      --md-tertiary: #705c2e; --md-tertiary-cont: #fbe0a6; --md-on-tertiary-cont: #251a00;",
        "    }",
        "    * { box-sizing: border-box; }",
        "    html {",
        "      scroll-behavior: smooth;",
        "      font-size: clamp(16px, 0.65vw + 10px, 25px);",
        "    }",
        "    body {",
        "      font-family: var(--font-sans);",
        "      background: var(--md-bg);",
        "      color: var(--md-text);",
        "      margin: 0;",
        "      padding: 1.15rem 1.45rem 4.2rem;",
        "      line-height: 1.5;",
        "      -webkit-font-smoothing: antialiased;",
        "      transition: background-color 0.28s var(--md-effects), color 0.28s var(--md-effects);",
        "    }",
        "    :focus-visible { outline: 2px solid var(--md-primary); outline-offset: 3px; }",
        "    @keyframes m3Enter {",
        "      from { opacity: 0; transform: translateY(12px) scale(0.99); }",
        "      to { opacity: 1; transform: translateY(0) scale(1); }",
        "    }",
        "    /* Adaptive M3 Desktop Shell: Navigation Rail + Full-Fluid Main Area */",
        "    .container {",
        "      width: 100%;",
        "      max-width: none;",
        "      margin: 0 auto;",
        "      display: grid;",
        "      grid-template-columns: 5.2rem minmax(0, 1fr);",
        "      gap: 1.35rem;",
        "      align-items: start;",
        "    }",
        "    .m3-main { min-width: 0; }",
        "    /* Material 3 Expressive Navigation Rail (Desktop >= 1024px) */",
        "    .m3-nav-rail {",
        "      position: sticky;",
        "      top: 1.15rem;",
        "      min-height: calc(100vh - 2.3rem);",
        "      background: var(--md-surf-low);",
        "      border: 1px solid color-mix(in srgb, var(--md-outline-var) 45%, transparent);",
        "      border-radius: var(--md-shape-xxl);",
        "      padding: 1.1rem 0.55rem;",
        "      display: flex;",
        "      flex-direction: column;",
        "      align-items: center;",
        "      gap: 0.9rem;",
        "      box-shadow: var(--md-elev-1);",
        "    }",
        "    .rail-fab {",
        "      width: 3.25rem; height: 3.25rem;",
        "      border-radius: 1.1rem;",
        "      background: var(--md-primary-cont);",
        "      color: var(--md-on-primary-cont);",
        "      display: grid; place-items: center;",
        "      text-decoration: none;",
        "      margin-bottom: 0.4rem;",
        "      transition: border-radius 0.38s var(--md-spring-fast), transform 0.38s var(--md-spring-fast);",
        "    }",
        "    .rail-fab:hover { border-radius: 9999px; transform: scale(1.06); }",
        "    .rail-fab svg { width: 1.5rem; height: 1.5rem; }",
        "    .rail-item {",
        "      width: 100%;",
        "      text-decoration: none;",
        "      color: var(--md-text-muted);",
        "      display: flex;",
        "      flex-direction: column;",
        "      align-items: center;",
        "      gap: 0.3rem;",
        "      padding: 0.3rem 0.15rem;",
        "      font-size: 0.78rem;",
        "      font-weight: 700;",
        "      transition: color 0.2s var(--md-effects);",
        "    }",
        "    .rail-pill {",
        "      width: 3.6rem; height: 2.0rem;",
        "      border-radius: var(--md-shape-full);",
        "      display: grid; place-items: center;",
        "      transition: background-color 0.2s var(--md-effects), transform 0.35s var(--md-spring-fast);",
        "    }",
        "    .rail-item svg { width: 1.28rem; height: 1.28rem; }",
        "    .rail-item:hover { color: var(--md-text); }",
        "    .rail-item:hover .rail-pill { background: color-mix(in srgb, var(--md-primary) 16%, transparent); transform: scale(1.06); }",
        "    .rail-item.is-active { color: var(--md-text); }",
        "    .rail-item.is-active .rail-pill { background: var(--md-secondary-cont); color: var(--md-on-secondary-cont); }",
        "    /* Sticky M3 Expressive Top App Bar (Single Row on Desktop) */",
        "    .m3-topbar {",
        "      position: sticky;",
        "      top: 18px;",
        "      z-index: 40;",
        "      background: transparent;",
        "      border: none;",
        "      box-shadow: none;",
        "      padding: 0;",
        "      display: flex;",
        "      flex-wrap: nowrap;",
        "      align-items: center;",
        "      justify-content: space-between;",
        "      gap: 12px;",
        "      margin-bottom: 20px;",
        "      pointer-events: none;",
        "    }",
        "    .brand-cluster, .toolbar-cluster {",
        "      pointer-events: auto;",
        "      background: color-mix(in srgb, var(--md-surf-low) 90%, transparent);",
        "      backdrop-filter: blur(16px);",
        "      -webkit-backdrop-filter: blur(16px);",
        "      border: 1px solid color-mix(in srgb, var(--md-outline-var) 48%, transparent);",
        "      border-radius: var(--md-shape-full);",
        "      box-shadow: var(--md-elev-1);",
        "      padding: 0.45rem 0.65rem;",
        "    }",
        "    .brand-cluster { display: flex; align-items: center; gap: 0.5rem; min-width: 0; }",
        "    .brand-pill {",
        "      display: inline-flex; align-items: center;",
        "      background: var(--md-primary-cont);",
        "      color: var(--md-on-primary-cont);",
        "      padding: 0.5rem 1.05rem;",
        "      border-radius: var(--md-shape-full);",
        "      font-weight: 800;",
        "      font-size: 0.88rem;",
        "      letter-spacing: 0.05em;",
        "      text-transform: uppercase;",
        "      white-space: nowrap;",
        "    }",
        "    .mode-pill {",
        "      background: var(--md-surf-high);",
        "      color: var(--md-text-muted);",
        "      padding: 0.48rem 0.9rem;",
        "      border-radius: var(--md-shape-full);",
        "      font-weight: 700;",
        "      font-size: 0.85rem;",
        "      white-space: nowrap;",
        "    }",
        "    .m3-nav-pills { display: none; align-items: center; gap: 0.25rem; }",
        "    .m3-nav-link {",
        "      text-decoration: none;",
        "      color: var(--md-text-muted);",
        "      font-size: 0.86rem;",
        "      font-weight: 700;",
        "      padding: 0.5rem 0.8rem;",
        "      border-radius: var(--md-shape-full);",
        "      white-space: nowrap;",
        "      transition: background-color 0.2s var(--md-effects), color 0.2s var(--md-effects);",
        "    }",
        "    .m3-nav-link:hover { background: color-mix(in srgb, var(--md-primary) 12%, transparent); color: var(--md-text); }",
        "    .toolbar-cluster { display: flex; flex-wrap: nowrap; align-items: center; gap: 8px; }",
        "    /* Material 3 Expressive Connected Button Group */",
        "    .m3-btn-group { display: inline-flex; gap: 3px; align-items: center; }",
        "    .m3-group-btn {",
        "      position: relative;",
        "      overflow: hidden;",
        "      appearance: none;",
        "      border: none;",
        "      background: var(--md-surf-high);",
        "      color: var(--md-text);",
        "      font-family: inherit;",
        "      font-size: 0.86rem;",
        "      font-weight: 700;",
        "      padding: 0.54rem 0.95rem;",
        "      border-radius: 7px;",
        "      cursor: pointer;",
        "      white-space: nowrap;",
        "      transition: border-radius 0.38s var(--md-spring-fast), background-color 0.2s var(--md-effects), transform 0.38s var(--md-spring-fast), color 0.2s var(--md-effects);",
        "    }",
        "    .m3-group-btn::after { content: ''; position: absolute; inset: 0; background: currentColor; opacity: 0; transition: opacity 0.18s var(--md-effects); pointer-events: none; }",
        "    .m3-group-btn:hover::after { opacity: 0.08; }",
        "    .m3-group-btn:first-child { border-radius: 9999px 7px 7px 9999px; }",
        "    .m3-group-btn:last-child { border-radius: 7px 9999px 9999px 7px; }",
        "    .m3-group-btn:active { border-radius: var(--md-shape-full); transform: scale(0.94); }",
        "    .m3-group-btn.is-selected {",
        "      background: var(--md-primary);",
        "      color: var(--md-on-primary);",
        "      border-radius: var(--md-shape-full);",
        "      padding-inline: 14px;",
        "    }",
        "    .m3-toggle-pill {",
        "      position: relative;",
        "      overflow: hidden;",
        "      appearance: none;",
        "      border: none;",
        "      background: var(--md-secondary-cont);",
        "      color: var(--md-on-secondary-cont);",
        "      font-family: inherit;",
        "      font-size: 0.86rem;",
        "      font-weight: 700;",
        "      padding: 0.54rem 1.05rem;",
        "      border-radius: var(--md-shape-full);",
        "      cursor: pointer;",
        "      white-space: nowrap;",
        "      transition: border-radius 0.38s var(--md-spring-fast), transform 0.38s var(--md-spring-fast);",
        "    }",
        "    .m3-toggle-pill::after { content: ''; position: absolute; inset: 0; background: currentColor; opacity: 0; transition: opacity 0.18s var(--md-effects); }",
        "    .m3-toggle-pill:hover { border-radius: var(--md-shape-md); transform: translateY(-1px); }",
        "    .m3-toggle-pill:hover::after { opacity: 0.08; }",
        "    .m3-toggle-pill:active { transform: scale(0.95); }",
        "    /* Expressive Hero Bento Stage (Zero Dead Space) */",
        "    .m3-hero-bento {",
        "      display: grid;",
        "      grid-template-columns: minmax(0, 1.15fr) minmax(0, 1.25fr);",
        "      gap: 16px;",
        "      margin-bottom: 18px;",
        "      align-items: stretch;",
        "      animation: m3Enter 0.48s var(--md-spring-slow) both;",
        "    }",
        "    .m3-hero {",
        "      position: relative;",
        "      overflow: hidden;",
        "      background: var(--md-surf-low);",
        "      border: 1px solid color-mix(in srgb, var(--md-outline-var) 45%, transparent);",
        "      border-radius: var(--md-shape-xxl);",
        "      padding: 1.65rem 1.8rem;",
        "      display: flex;",
        "      flex-direction: column;",
        "      justify-content: center;",
        "      gap: 1.2rem;",
        "    }",
        "    .m3-hero::before {",
        "      content: '';",
        "      position: absolute;",
        "      width: 20rem; height: 20rem;",
        "      right: -6rem; top: -6.5rem;",
        "      border-radius: 50%;",
        "      background: radial-gradient(circle, color-mix(in srgb, var(--md-primary) 16%, transparent) 0%, transparent 70%);",
        "      pointer-events: none;",
        "    }",
        "    .hero-top { display: flex; align-items: center; gap: 1.2rem; position: relative; z-index: 1; }",
        "    .hero-emblem { position: relative; width: 4.4rem; height: 4.4rem; flex-shrink: 0; display: grid; place-items: center; }",
        "    .m3-cookie-shape { width: 4.4rem; height: 4.4rem; transition: transform 0.55s var(--md-spring-default); }",
        "    .m3-hero:hover .m3-cookie-shape { transform: rotate(24deg) scale(1.06); }",
        "    .hero-wave-glyph { position: absolute; width: 1.85rem; height: 1.85rem; color: var(--md-on-primary-cont); }",
        "    .hero-kicker { display: inline-block; font-size: 0.80rem; font-weight: 800; letter-spacing: 0.08em; text-transform: uppercase; color: var(--md-primary); margin-bottom: 0.25rem; }",
        "    .hero-title { margin: 0 0 0.4rem; font-size: clamp(1.85rem, 2.5vw, 2.65rem); font-weight: 800; letter-spacing: -0.03em; line-height: 1.08; }",
        "    .hero-sub { margin: 0; color: var(--md-text-muted); font-size: 1.05rem; word-break: break-word; }",
        "    .hero-highlights {",
        "      position: relative; z-index: 1;",
        "      display: grid; grid-template-columns: repeat(3, minmax(0, 1fr)); gap: 0.65rem;",
        "    }",
        "    .hero-hl-box {",
        "      background: var(--md-surf);",
        "      border-radius: 1.2rem;",
        "      padding: 0.8rem 1rem;",
        "      display: flex; flex-direction: column; gap: 0.2rem;",
        "    }",
        "    .hero-hl-k { font-size: 0.78rem; font-weight: 800; text-transform: uppercase; letter-spacing: 0.05em; color: var(--md-text-muted); }",
        "    .hero-hl-v { font-family: var(--font-mono); font-size: 1.08rem; font-weight: 800; }",
        "    .hero-matchup-strip { display: flex; flex-wrap: wrap; align-items: center; gap: 0.6rem; position: relative; z-index: 1; }",
        "    .matchup-pill {",
        "      display: inline-flex; align-items: center; gap: 0.55rem;",
        "      flex: 1 1 14rem; min-width: 0;",
        "      background: var(--md-surf);",
        "      border: 1px solid color-mix(in srgb, var(--md-outline-var) 45%, transparent);",
        "      border-radius: var(--md-shape-full);",
        "      padding: 0.5rem 0.95rem;",
        "      font-size: 0.88rem;",
        "      font-weight: 700;",
        "      max-width: 100%;",
        "    }",
        "    .matchup-dot { width: 0.62rem; height: 0.62rem; border-radius: 50%; flex-shrink: 0; }",
        "    .matchup-name { white-space: nowrap; overflow: hidden; text-overflow: ellipsis; max-width: 100%; }",
        "    /* Expressive KPI Bento Grid (Compact 2-Row Bento) */",
        "    .m3-kpi-grid {",
        "      display: grid;",
        "      grid-template-columns: repeat(4, minmax(0, 1fr));",
        "      gap: 0.75rem;",
        "    }",
        "    .kpi-tile {",
        "      position: relative;",
        "      overflow: hidden;",
        "      background: var(--md-surf-low);",
        "      border: 1px solid color-mix(in srgb, var(--md-outline-var) 42%, transparent);",
        "      border-radius: var(--md-shape-xl);",
        "      padding: 1.05rem 1.2rem;",
        "      display: flex;",
        "      flex-direction: column;",
        "      justify-content: space-between;",
        "      gap: 0.45rem;",
        "      grid-column: span 2;",
        "      transition: transform 0.4s var(--md-spring-default), border-radius 0.4s var(--md-spring-fast), background-color 0.2s var(--md-effects);",
        "    }",
        "    .kpi-tile:hover { transform: translateY(-2px); background: var(--md-surf); border-radius: 1.35rem; }",
        "    .kpi-ring-tile { flex-direction: row; align-items: center; justify-content: flex-start; gap: 1.1rem; grid-column: span 4; background: var(--md-surf); }",
        "    .m3-clover-bg { position: absolute; right: -0.9rem; bottom: -1rem; width: 5.0rem; height: 5.0rem; opacity: 0.35; pointer-events: none; transition: transform 0.5s var(--md-spring-default); }",
        "    .kpi-tile:hover .m3-clover-bg { transform: rotate(15deg) scale(1.08); }",
        "    .ring-wrap { position: relative; width: 4.8rem; height: 4.8rem; flex-shrink: 0; display: grid; place-items: center; }",
        "    .m3-wavy-ring { width: 4.8rem; height: 4.8rem; }",
        "    .ring-pct { position: absolute; font-family: var(--font-mono); font-size: 1.02rem; font-weight: 800; color: var(--md-text); }",
        "    .ring-meta { display: flex; flex-direction: column; gap: 0.2rem; min-width: 0; }",
        "    .kpi-kicker { font-size: 0.80rem; font-weight: 800; text-transform: uppercase; letter-spacing: 0.06em; color: var(--md-text-muted); }",
        "    .kpi-val { font-family: var(--font-mono); font-size: 1.65rem; font-weight: 800; letter-spacing: -0.02em; font-variant-numeric: tabular-nums; position: relative; z-index: 1; }",
        "    .kpi-sub { font-size: 0.90rem; color: var(--md-text-muted); position: relative; z-index: 1; }",
        "    /* Side-by-Side Tonal Track Cards */",
        "    .grid { display: grid; grid-template-columns: repeat(2, minmax(0, 1fr)); gap: 18px; margin-bottom: 18px; }",
        "    .m3-card {",
        "      background: var(--md-surf-low);",
        "      border: 1px solid color-mix(in srgb, var(--md-outline-var) 42%, transparent);",
        "      border-radius: 1.85rem;",
        "      padding: 1.4rem 1.55rem;",
        "      transition: transform 0.42s var(--md-spring-default), box-shadow 0.3s var(--md-effects);",
        "      animation: m3Enter 0.52s var(--md-spring-slow) both;",
        "    }",
        "    .m3-card:hover { transform: translateY(-2px); box-shadow: var(--md-elev-1); }",
        "    .track-head { display: flex; align-items: center; gap: 0.9rem; margin-bottom: 1rem; }",
        "    .m3-shape-avatar {",
        "      width: 3.1rem; height: 3.1rem; flex-shrink: 0; display: grid; place-items: center;",
        "      font-weight: 800; font-size: 1.2rem;",
        "      transition: border-radius 0.38s var(--md-spring-fast), transform 0.38s var(--md-spring-fast);",
        "    }",
        "    .role-a-avatar { background: var(--md-primary-cont); color: var(--md-on-primary-cont); border-radius: 1rem 1.6rem 1rem 1.6rem; }",
        "    .role-b-avatar { background: var(--md-tertiary-cont); color: var(--md-on-tertiary-cont); border-radius: 1.6rem 1rem 1.6rem 1rem; }",
        "    .m3-card:hover .m3-shape-avatar { border-radius: var(--md-shape-full); transform: scale(1.08) rotate(-4deg); }",
        "    .track-head-text { flex: 1; min-width: 0; }",
        "    .track-role-kicker { display: block; font-size: 0.80rem; font-weight: 800; letter-spacing: 0.06em; text-transform: uppercase; color: var(--md-text-muted); }",
        "    .track-name { margin: 0.12rem 0 0; font-size: 1.30rem; font-weight: 800; white-space: nowrap; overflow: hidden; text-overflow: ellipsis; }",
        "    .m3-chip { background: var(--md-surf-high); color: var(--md-text-muted); padding: 0.42rem 0.88rem; border-radius: var(--md-shape-full); font-size: 0.84rem; font-weight: 700; white-space: nowrap; }",
        "    .hero-stat-container {",
        "      border-radius: 1.45rem;",
        "      padding: 1.1rem 1.3rem;",
        "      display: flex;",
        "      align-items: center;",
        "      justify-content: space-between;",
        "      gap: 0.9rem;",
        "      margin-bottom: 0.9rem;",
        "    }",
        "    .role-a-hero { background: var(--md-primary-cont); color: var(--md-on-primary-cont); }",
        "    .role-b-hero { background: var(--md-tertiary-cont); color: var(--md-on-tertiary-cont); }",
        "    .hero-stat-col { display: flex; flex-direction: column; gap: 0.22rem; }",
        "    .hero-stat-right { align-items: flex-end; text-align: right; }",
        "    .hero-stat-kicker { font-size: 0.78rem; font-weight: 800; text-transform: uppercase; letter-spacing: 0.06em; opacity: 0.88; }",
        "    .hero-stat-num { font-family: var(--font-mono); font-size: 1.82rem; font-weight: 800; letter-spacing: -0.02em; font-variant-numeric: tabular-nums; }",
        "    .hero-stat-sub { font-size: 0.90rem; opacity: 0.90; font-variant-numeric: tabular-nums; }",
        "    /* Embedded LUFS Loudness Scale Meter */",
        "    .m3-lufs-meter {",
        "      background: var(--md-surf);",
        "      border-radius: 1.2rem;",
        "      padding: 0.9rem 1.05rem 0.75rem;",
        "      margin-bottom: 0.9rem;",
        "    }",
        "    .lufs-scale-head { display: flex; justify-content: space-between; align-items: center; flex-wrap: wrap; gap: 0.45rem; font-size: 0.86rem; font-weight: 700; color: var(--md-text-muted); margin-bottom: 0.6rem; }",
        "    .lufs-head-title { display: inline-flex; align-items: center; flex-wrap: wrap; gap: 0.45rem; color: var(--md-text); }",
        "    .lufs-ref-pill { background: var(--md-surf-highest); color: var(--md-text-muted); padding: 0.18rem 0.55rem; border-radius: var(--md-shape-full); font-size: 0.74rem; font-weight: 700; }",
        "    .lufs-track { position: relative; height: 0.82rem; background: var(--md-surf-highest); border-radius: var(--md-shape-full); }",
        "    .lufs-zone { position: absolute; top: 0; bottom: 0; background: color-mix(in srgb, var(--md-ok) 28%, transparent); border-radius: 4px; z-index: 1; }",
        "    .lufs-fill { position: absolute; left: 0; top: 0; bottom: 0; border-radius: var(--md-shape-full); opacity: 0.88; transition: width 0.5s var(--md-spring-default); z-index: 2; }",
        "    .lufs-target { position: absolute; top: -0.22rem; bottom: -0.22rem; width: 2.5px; background: var(--md-text); opacity: 0.78; border-radius: 2px; z-index: 3; }",
        "    .lufs-thumb { position: absolute; top: 50%; width: 1.1rem; height: 1.1rem; border-radius: 50%; background: var(--md-surf-lowest); border: 3px solid var(--md-primary); transform: translate(-50%, -50%); z-index: 4; box-shadow: var(--md-elev-1); }",
        "    .lufs-scale-ticks { position: relative; display: flex; justify-content: space-between; font-size: 0.76rem; font-weight: 700; color: var(--md-text-muted); margin-top: 0.42rem; }",
        "    .lufs-scale-ticks .tick-mid { position: absolute; transform: translateX(-50%); color: var(--md-text); }",
        "    /* Mini 4-Band Spectral Energy Share Card */",
        "    .mini-spec-card { background: var(--md-surf); border-radius: 1.3rem; padding: 0.95rem 1.05rem; margin-top: 0.9rem; }",
        "    .mini-spec-head { display: flex; justify-content: space-between; align-items: baseline; flex-wrap: wrap; gap: 0.4rem; font-size: 0.86rem; font-weight: 700; color: var(--md-text-muted); margin-bottom: 0.65rem; }",
        "    .spec-stack-bar { display: flex; gap: 3px; height: 0.85rem; width: 100%; margin-bottom: 0.85rem; }",
        "    .spec-stack-seg { height: 100%; border-radius: 4px; transition: flex 0.45s var(--md-spring-default), transform 0.25s var(--md-spring-fast); }",
        "    .spec-stack-seg:first-child { border-radius: 9999px 4px 4px 9999px; }",
        "    .spec-stack-seg:last-child { border-radius: 4px 9999px 9999px 4px; }",
        "    .spec-stack-seg:hover { transform: scaleY(1.22); }",
        "    .spec-band-grid { display: grid; grid-template-columns: repeat(2, minmax(0, 1fr)); gap: 0.65rem 1rem; }",
        "    .spec-band-item { display: flex; flex-direction: column; gap: 0.32rem; }",
        "    .spec-band-top { display: flex; justify-content: space-between; align-items: baseline; gap: 0.4rem; }",
        "    .spec-band-name { display: inline-flex; align-items: center; gap: 0.38rem; font-size: 0.84rem; font-weight: 700; color: var(--md-text); }",
        "    .spec-band-dot { width: 0.55rem; height: 0.55rem; border-radius: 50%; flex-shrink: 0; }",
        "    .spec-band-freq { font-size: 0.74rem; font-weight: 600; color: var(--md-text-muted); }",
        "    .spec-band-val { font-size: 0.84rem; font-weight: 700; white-space: nowrap; }",
        "    .spec-band-track { height: 0.42rem; width: 100%; background: var(--md-surf-highest); border-radius: var(--md-shape-full); overflow: hidden; }",
        "    .spec-band-fill { height: 100%; border-radius: var(--md-shape-full); transition: width 0.45s var(--md-spring-default); }",
        "    /* Material 3 Expressive Segmented List */",
        "    .m3-seg-list { display: flex; flex-direction: column; gap: 0.24rem; }",
        "    .m3-seg-item {",
        "      background: var(--md-surf);",
        "      padding: 0.78rem 1rem;",
        "      border-radius: 0.45rem;",
        "      display: flex;",
        "      align-items: center;",
        "      justify-content: space-between;",
        "      gap: 0.75rem;",
        "      flex-wrap: wrap;",
        "      transition: background-color 0.2s var(--md-effects);",
        "    }",
        "    .m3-seg-item:first-child { border-radius: 1.25rem 1.25rem 0.45rem 0.45rem; }",
        "    .m3-seg-item:last-child { border-radius: 0.45rem 0.45rem 1.25rem 1.25rem; }",
        "    .m3-seg-item:only-child { border-radius: 1.25rem; }",
        "    .m3-seg-item:hover { background: var(--md-surf-high); }",
        "    .seg-k { font-size: 0.92rem; font-weight: 600; color: var(--md-text-muted); }",
        "    .seg-v { font-size: 1.02rem; font-weight: 700; text-align: right; }",
        "    .seg-muted { font-weight: 500; color: var(--md-text-muted); font-size: 0.88rem; }",
        "    .mono { font-family: var(--font-mono); font-variant-numeric: tabular-nums; }",
        "    /* Status & Tonal Pills */",
        "    .m3-status-pill, .badge {",
        "      display: inline-flex; align-items: center; gap: 0.3rem;",
        "      padding: 0.3rem 0.78rem; border-radius: var(--md-shape-full);",
        "      font-family: var(--font-mono); font-size: 0.86rem; font-weight: 800;",
        "    }",
        "    .chip-ok, .badge-green { background: var(--md-ok-cont); color: var(--md-ok); }",
        "    .chip-warn, .badge-yellow { background: var(--md-warn-cont); color: var(--md-warn); }",
        "    .chip-error, .badge-red { background: var(--md-err-cont); color: var(--md-err); }",
        "    .chip-neutral { background: var(--md-surf-highest); color: var(--md-text-muted); }",
        "    /* Two-Column Desktop Analytics Grid for Mix Audit & Arrangement */",
        "    .m3-analytics-grid {",
        "      display: grid;",
        "      grid-template-columns: minmax(0, 1.05fr) minmax(0, 1fr);",
        "      gap: 18px;",
        "      align-items: start;",
        "      margin-bottom: 18px;",
        "    }",
        "    .m3-analytics-grid .m3-section-wrap { margin-bottom: 0; }",
        "    /* Collapsible Expressive Sections */",
        "    .m3-section-wrap { scroll-margin-top: 84px; margin-bottom: 18px; animation: m3Enter 0.56s var(--md-spring-slow) both; }",
        "    details {",
        "      background: var(--md-surf-low);",
        "      border: 1px solid color-mix(in srgb, var(--md-outline-var) 42%, transparent);",
        "      border-radius: 1.85rem;",
        "      padding: 1.35rem 1.55rem;",
        "      transition: border-radius 0.38s var(--md-spring-default), box-shadow 0.25s var(--md-effects);",
        "    }",
        "    details[open] { border-radius: 1.85rem 1.85rem 1.5rem 1.5rem; box-shadow: var(--md-elev-1); }",
        "    summary {",
        "      position: relative;",
        "      list-style: none;",
        "      display: flex;",
        "      align-items: center;",
        "      justify-content: space-between;",
        "      gap: 0.75rem;",
        "      padding-right: 3.2rem;",
        "      min-height: 2.5rem;",
        "      font-weight: 800;",
        "      font-size: 1.28rem;",
        "      letter-spacing: -0.015em;",
        "      cursor: pointer;",
        "      color: var(--md-text);",
        "      outline: none;",
        "      user-select: none;",
        "    }",
        "    summary::-webkit-details-marker { display: none; }",
        "    summary::before {",
        "      content: '';",
        "      position: absolute;",
        "      right: 0;",
        "      top: 50%;",
        "      transform: translateY(-50%);",
        "      width: 2.5rem; height: 2.5rem;",
        "      border-radius: var(--md-shape-full);",
        "      background: var(--md-surf-high);",
        "      transition: background-color 0.2s var(--md-effects), border-radius 0.38s var(--md-spring-fast), transform 0.35s var(--md-spring-fast);",
        "    }",
        "    summary:hover::before { background: var(--md-primary-cont); border-radius: var(--md-shape-md); }",
        "    summary::after {",
        "      content: '';",
        "      position: absolute;",
        "      right: 0;",
        "      top: 50%;",
        "      width: 2.5rem; height: 2.5rem;",
        "      transform: translateY(-50%) rotate(0deg);",
        "      background-color: var(--md-primary);",
        f"      -webkit-mask: {chevron_mask} center / 18px 18px no-repeat;",
        f"      mask: {chevron_mask} center / 18px 18px no-repeat;",
        "      transition: transform 0.42s var(--md-spring-fast), background-color 0.2s var(--md-effects);",
        "    }",
        "    summary:hover::after { background-color: var(--md-on-primary-cont); }",
        "    details[open] > summary::after { transform: translateY(-50%) rotate(180deg); }",
        "    .section-body { margin-top: 18px; }",
        "    /* Segmented Comparison Table & Responsive Mobile Card-Table */",
        "    table { width: 100%; border-collapse: separate; border-spacing: 0 3px; }",
        "    th { text-align: left; padding: 0.5rem 1rem 0.65rem; font-size: 0.82rem; font-weight: 800; text-transform: uppercase; letter-spacing: 0.06em; color: var(--md-text-muted); }",
        "    td { padding: 0.85rem 1rem; background: var(--md-surf); font-size: 0.98rem; font-variant-numeric: tabular-nums; transition: background-color 0.2s var(--md-effects); }",
        "    tbody tr td:first-child { border-radius: 0.45rem 0 0 0.45rem; font-weight: 700; }",
        "    tbody tr td:last-child { border-radius: 0 0.45rem 0.45rem 0; }",
        "    tbody tr:first-child td:first-child { border-top-left-radius: 1.25rem; }",
        "    tbody tr:first-child td:last-child { border-top-right-radius: 1.25rem; }",
        "    tbody tr:last-child td:first-child { border-bottom-left-radius: 1.25rem; }",
        "    tbody tr:last-child td:last-child { border-bottom-right-radius: 1.25rem; }",
        "    tbody tr:hover td { background: var(--md-surf-high); }",
        "    .alert-row { display: flex; flex-wrap: wrap; gap: 0.65rem; margin-top: 1rem; }",
        "    .alert-pill { display: inline-flex; align-items: center; gap: 0.65rem; padding: 0.7rem 1rem; border-radius: 1.25rem; font-size: 0.94rem; font-weight: 600; }",
        "    .subhead-row { display: flex; align-items: center; justify-content: space-between; flex-wrap: wrap; gap: 0.5rem; margin: 1.35rem 0 0.65rem; }",
        "    .subhead { margin: 0; font-size: 0.86rem; font-weight: 800; text-transform: uppercase; letter-spacing: 0.06em; color: var(--md-text-muted); }",
        "    .scale-legend { font-size: 0.82rem; color: var(--md-text-muted); font-family: var(--font-mono); }",
        "    /* Spectral Diverging Bars inside Segmented List */",
        "    .spectral-row { display: grid; grid-template-columns: 13rem 1fr 5.2rem; align-items: center; gap: 0.9rem; }",
        "    .spectral-track { position: relative; height: 0.92rem; background: var(--md-surf-highest); border-radius: var(--md-shape-full); overflow: hidden; }",
        "    .spectral-zero { position: absolute; left: 50%; top: 0; bottom: 0; width: 2px; background: var(--md-outline); z-index: 2; opacity: 0.6; }",
        "    .spectral-fill { position: absolute; top: 2px; bottom: 2px; border-radius: var(--md-shape-full); transition: width 0.5s var(--md-spring-default); }",
        "    .spectral-pos { background: var(--md-ok); }",
        "    .spectral-neg { background: var(--md-warn); }",
        "    .spectral-even { background: var(--md-primary); }",
        "    /* Wavy Coverage Cards & Interactive Timelines */",
        "    .cov-grid { display: grid; grid-template-columns: repeat(auto-fit, minmax(14rem, 1fr)); gap: 0.75rem; margin-bottom: 0.9rem; }",
        "    .cov-card { background: var(--md-surf); border-radius: 1.35rem; padding: 1.05rem 1.2rem; display: flex; flex-direction: column; gap: 0.65rem; font-size: 1.0rem; }",
        "    .m3-wavy-linear { width: 100%; height: 1.45rem; display: block; }",
        "    .timeline-box { background: var(--md-surf); border-radius: 1.35rem; padding: 1.15rem; margin-bottom: 0.9rem; }",
        "    .timeline-row { margin-bottom: 1rem; }",
        "    .timeline-row:last-of-type { margin-bottom: 0; }",
        "    .timeline-meta { display: flex; justify-content: space-between; font-size: 0.92rem; font-weight: 700; color: var(--md-text-muted); margin-bottom: 0.45rem; }",
        "    .timeline-track { position: relative; height: 1.95rem; background: var(--md-surf-highest); border-radius: var(--md-shape-full); overflow: hidden; }",
        "    .timeline-seg {",
        "      position: absolute; top: 0.2rem; bottom: 0.2rem; border-radius: var(--md-shape-full); cursor: pointer;",
        "      transition: transform 0.32s var(--md-spring-fast), filter 0.2s var(--md-effects);",
        "    }",
        "    .timeline-seg:hover, .timeline-seg:focus-visible { transform: scaleY(1.18); filter: brightness(1.12); z-index: 3; outline: none; }",
        "    .seg-shared { background: var(--md-primary); }",
        "    .seg-cut { background: var(--md-warn); }",
        "    .seg-added { background: var(--md-ok); }",
        "    .timeline-footer { display: flex; flex-wrap: wrap; align-items: center; justify-content: space-between; gap: 0.75rem; margin-top: 0.95rem; padding-top: 0.85rem; border-top: 1px solid color-mix(in srgb, var(--md-outline-var) 45%, transparent); }",
        "    .legend { display: flex; flex-wrap: wrap; gap: 0.9rem; font-size: 0.88rem; font-weight: 600; color: var(--md-text-muted); }",
        "    .legend-item { display: inline-flex; align-items: center; gap: 0.45rem; }",
        "    .dot { width: 0.7rem; height: 0.7rem; border-radius: 0.25rem; display: inline-block; }",
        "    .timeline-inspector {",
        "      display: inline-flex; align-items: center; gap: 0.5rem; flex-wrap: wrap;",
        "      background: var(--md-surf-high); padding: 0.45rem 0.9rem; border-radius: var(--md-shape-full);",
        "      font-size: 0.88rem; font-weight: 600; color: var(--md-text-muted);",
        "    }",
        "    .gap-lists { display: grid; grid-template-columns: repeat(auto-fit, minmax(14rem, 1fr)); gap: 0.75rem; }",
        "    .gap-box { background: var(--md-surf); border-radius: 1.35rem; padding: 1.05rem 1.2rem; }",
        "    .gap-box h4 { margin: 0 0 0.7rem; font-size: 0.98rem; }",
        "    /* Shared Sections Toolbar & Inline Match Bars */",
        "    .sections-toolbar { display: flex; flex-wrap: wrap; align-items: center; justify-content: space-between; gap: 10px; margin-bottom: 14px; }",
        "    .mini-match-cell { display: flex; align-items: center; gap: 8px; }",
        "    .mini-match-track { width: 56px; height: 6px; background: var(--md-surf-highest); border-radius: var(--md-shape-full); overflow: hidden; }",
        "    .mini-match-fill { height: 100%; background: var(--md-primary); border-radius: var(--md-shape-full); }",
        "    /* Mobile Floating Dock & M3 Snackbar */",
        "    .m3-mobile-dock { display: none; }",
        "    .m3-snackbar {",
        "      position: fixed; left: 50%; bottom: 24px;",
        "      transform: translate(-50%, 120px);",
        "      background: var(--md-inv-surf); color: var(--md-inv-on-surf);",
        "      padding: 11px 18px; border-radius: var(--md-shape-md);",
        "      font-size: 0.84rem; font-weight: 700; box-shadow: var(--md-elev-2);",
        "      z-index: 60; opacity: 0; pointer-events: none;",
        "      transition: transform 0.4s var(--md-spring-fast), opacity 0.25s var(--md-effects);",
        "    }",
        "    .m3-snackbar.is-visible { transform: translate(-50%, 0); opacity: 1; }",
        "    /* Expanded Breakpoint (1024px - 1279px): Stack Analytics, Keep Rail */",
        "    @media (max-width: 1279px) {",
        "      .m3-hero-bento { grid-template-columns: 1fr; }",
        "      .m3-analytics-grid { grid-template-columns: 1fr; }",
        "      .m3-analytics-grid .m3-section-wrap { margin-bottom: 18px; }",
        "      .m3-analytics-grid .m3-section-wrap:last-child { margin-bottom: 0; }",
        "    }",
        "    /* Medium Tablet Breakpoint (721px - 1023px): Top Nav Replaces Rail */",
        "    @media (max-width: 1023px) {",
        "      .container { grid-template-columns: 1fr; }",
        "      .m3-nav-rail { display: none; }",
        "      .m3-nav-pills { display: inline-flex; flex-wrap: wrap; }",
        "      .m3-topbar { flex-wrap: wrap; }",
        "      .brand-cluster, .toolbar-cluster { flex-wrap: wrap; border-radius: 26px; }",
        "    }",
        "    /* Compact Mobile Breakpoint (<= 720px): Bottom Dock & Card-Tables */",
        "    @media (max-width: 720px) {",
        "      body { padding: 10px 10px 92px; }",
        "      .m3-topbar { position: static; flex-direction: column; align-items: stretch; gap: 8px; }",
        "      .brand-cluster, .toolbar-cluster { border-radius: 22px; padding: 10px; }",
        "      .m3-nav-pills { display: none; }",
        "      .toolbar-cluster { width: 100%; justify-content: flex-start; }",
        "      .hero-highlights { grid-template-columns: 1fr; }",
        "      .m3-kpi-grid { grid-template-columns: repeat(2, minmax(0, 1fr)); }",
        "      .kpi-tile { grid-column: span 1; }",
        "      .kpi-ring-tile { grid-column: span 2; }",
        "      .grid { grid-template-columns: 1fr; }",
        "      .spec-band-grid { grid-template-columns: 1fr; }",
        "      .spectral-row { grid-template-columns: 1fr; gap: 6px; }",
        "      .hero-stat-container { flex-direction: column; align-items: flex-start; }",
        "      .hero-stat-right { align-items: flex-start; text-align: left; }",
        "      details { padding: 16px; border-radius: 26px; }",
        "      /* Responsive Card-Table Transformation */",
        "      table, thead, tbody, tr, td { display: block; width: 100%; }",
        "      thead { display: none; }",
        "      tbody { display: flex; flex-direction: column; gap: 10px; }",
        "      tbody tr {",
        "        background: var(--md-surf);",
        "        border-radius: 20px;",
        "        padding: 10px 14px;",
        "      }",
        "      tbody tr td {",
        "        display: flex; align-items: center; justify-content: space-between; gap: 12px;",
        "        background: transparent !important;",
        "        padding: 7px 2px;",
        "        border-radius: 0 !important;",
        "        border-bottom: 1px solid color-mix(in srgb, var(--md-outline-var) 35%, transparent);",
        "      }",
        "      tbody tr td:last-child { border-bottom: none; }",
        "      tbody tr td::before {",
        "        content: attr(data-label);",
        "        font-size: 0.74rem; font-weight: 800; text-transform: uppercase;",
        "        letter-spacing: 0.05em; color: var(--md-text-muted);",
        "      }",
        "      .m3-mobile-dock {",
        "        position: fixed; left: 12px; right: 12px; bottom: 12px; z-index: 50;",
        "        display: flex; align-items: center; justify-content: space-around; gap: 4px;",
        "        background: color-mix(in srgb, var(--md-surf-high) 92%, transparent);",
        "        backdrop-filter: blur(18px); -webkit-backdrop-filter: blur(18px);",
        "        border: 1px solid color-mix(in srgb, var(--md-outline-var) 55%, transparent);",
        "        border-radius: var(--md-shape-full); padding: 6px; box-shadow: var(--md-elev-2);",
        "      }",
        "      .m3-mobile-dock a {",
        "        flex: 1; text-align: center; text-decoration: none;",
        "        color: var(--md-text); font-size: 0.74rem; font-weight: 800;",
        "        padding: 9px 6px; border-radius: var(--md-shape-full);",
        "      }",
        "      .m3-mobile-dock a:active { background: var(--md-primary-cont); color: var(--md-on-primary-cont); }",
        "      .m3-snackbar { bottom: 82px; }",
        "    }",
        "    @media (prefers-reduced-motion: reduce) {",
        "      *, *::before, *::after { transition: none !important; animation: none !important; }",
        "    }",
        "  </style>",
        "</head>",
        "<body>",
        "  <div class='container' id='top'>",
        "    <aside class='m3-nav-rail' aria-label='Section Navigation'>",
        "      <a class='rail-fab' href='#top' title='Back to top' aria-label='Back to top'>",
        "        <svg viewBox='0 0 24 24' fill='none' stroke='currentColor' stroke-width='2.3' stroke-linecap='round'><path d='M3 12v0M7 8v8M11 4v16M15 7v10M19 10v4M21 12v0'/></svg>",
        "      </a>",
        "      <a class='rail-item is-active' href='#top'>",
        "        <span class='rail-pill'><svg viewBox='0 0 24 24' fill='none' stroke='currentColor' stroke-width='2' stroke-linecap='round' stroke-linejoin='round'><rect x='3' y='3' width='7' height='9' rx='2'/><rect x='14' y='3' width='7' height='5' rx='2'/><rect x='14' y='12' width='7' height='9' rx='2'/><rect x='3' y='16' width='7' height='5' rx='2'/></svg></span>",
        "        <span>Overview</span>",
        "      </a>",
        "      <a class='rail-item' href='#sec-tracks'>",
        "        <span class='rail-pill'><svg viewBox='0 0 24 24' fill='none' stroke='currentColor' stroke-width='2' stroke-linecap='round' stroke-linejoin='round'><path d='M9 18V5l12-2v13'/><circle cx='6' cy='18' r='3'/><circle cx='18' cy='16' r='3'/></svg></span>",
        "        <span>Tracks</span>",
        "      </a>",
        "      <a class='rail-item' href='#sec-mix'>",
        "        <span class='rail-pill'><svg viewBox='0 0 24 24' fill='none' stroke='currentColor' stroke-width='2' stroke-linecap='round' stroke-linejoin='round'><line x1='4' y1='21' x2='4' y2='14'/><line x1='4' y1='10' x2='4' y2='3'/><line x1='12' y1='21' x2='12' y2='12'/><line x1='12' y1='8' x2='12' y2='3'/><line x1='20' y1='21' x2='20' y2='16'/><line x1='20' y1='12' x2='20' y2='3'/><line x1='1' y1='14' x2='7' y2='14'/><line x1='9' y1='8' x2='15' y2='8'/><line x1='17' y1='16' x2='23' y2='16'/></svg></span>",
        "        <span>Mix</span>",
        "      </a>",
        "      <a class='rail-item' href='#sec-arrangement'>",
        "        <span class='rail-pill'><svg viewBox='0 0 24 24' fill='none' stroke='currentColor' stroke-width='2' stroke-linecap='round' stroke-linejoin='round'><rect x='3' y='5' width='18' height='5' rx='2'/><rect x='3' y='14' width='12' height='5' rx='2'/></svg></span>",
        "        <span>Edit Map</span>",
        "      </a>",
        "      <a class='rail-item' href='#sec-sections'>",
        "        <span class='rail-pill'><svg viewBox='0 0 24 24' fill='none' stroke='currentColor' stroke-width='2' stroke-linecap='round' stroke-linejoin='round'><line x1='8' y1='6' x2='21' y2='6'/><line x1='8' y1='12' x2='21' y2='12'/><line x1='8' y1='18' x2='21' y2='18'/><line x1='3' y1='6' x2='3.01' y2='6'/><line x1='3' y1='12' x2='3.01' y2='12'/><line x1='3' y1='18' x2='3.01' y2='18'/></svg></span>",
        "        <span>Sections</span>",
        "      </a>",
        "    </aside>",
        "    <main class='m3-main'>",
        "      <nav class='m3-topbar' aria-label='Report Controls'>",
        "        <div class='brand-cluster'>",
        "          <span class='brand-pill'>audiodelta</span>",
        f"          <span class='mode-pill'>Mode: {html.escape(mode)}</span>",
        "          <div class='m3-nav-pills'>",
        "            <a class='m3-nav-link' href='#sec-tracks'>Tracks</a>",
        "            <a class='m3-nav-link' href='#sec-mix'>Mix Audit</a>",
        "            <a class='m3-nav-link' href='#sec-arrangement'>Arrangement</a>",
        "            <a class='m3-nav-link' href='#sec-sections'>Sections</a>",
        "          </div>",
        "        </div>",
        "        <div class='toolbar-cluster'>",
        "          <div class='m3-btn-group' role='group' aria-label='Color seed'>",
        "            <button type='button' class='m3-group-btn is-selected' data-seed='violet' onclick=\"setSeed('violet', this)\">Violet</button>",
        "            <button type='button' class='m3-group-btn' data-seed='cobalt' onclick=\"setSeed('cobalt', this)\">Cobalt</button>",
        "            <button type='button' class='m3-group-btn' data-seed='sage' onclick=\"setSeed('sage', this)\">Sage</button>",
        "            <button type='button' class='m3-group-btn' data-seed='coral' onclick=\"setSeed('coral', this)\">Coral</button>",
        "          </div>",
        "          <div class='m3-btn-group' role='group' aria-label='Sections'>",
        "            <button type='button' class='m3-group-btn' onclick='toggleAllDetails(true)'>Expand all</button>",
        "            <button type='button' class='m3-group-btn' onclick='toggleAllDetails(false)'>Collapse all</button>",
        "          </div>",
        "          <button type='button' class='m3-toggle-pill' id='themeToggle' onclick='toggleTheme()'>Light mode</button>",
        "        </div>",
        "      </nav>",
        "      <section class='m3-hero-bento'>",
        "        <header class='m3-hero'>",
        "          <div class='hero-top'>",
        "            <div class='hero-emblem'>",
        f"              {cookie_svg}",
        "              <svg class='hero-wave-glyph' viewBox='0 0 24 24' fill='none' stroke='currentColor' stroke-width='2.3' stroke-linecap='round' aria-hidden='true'><path d='M3 12v0M7 8v8M11 4v16M15 7v10M19 10v4M21 12v0'/></svg>",
        "            </div>",
        "            <div>",
        "              <span class='hero-kicker'>Material 3 Expressive Audio QA</span>",
        f"              <h1 class='hero-title'>{hero_headline}</h1>",
        f"              <p class='hero-sub'>Comparing <strong>{safe_a_name}</strong> (Song A) vs <strong>{safe_b_name}</strong> (Song B)</p>",
        "            </div>",
        "          </div>",
        "          <div class='hero-highlights'>",
        "            <div class='hero-hl-box'>",
        "              <span class='hero-hl-k'>Duration Delta</span>",
        f"              <span class='hero-hl-v'>{html.escape(dur_delta_txt)}</span>",
        "            </div>",
        "            <div class='hero-hl-box'>",
        "              <span class='hero-hl-k'>Tempo &amp; Format</span>",
        f"              <span class='hero-hl-v'>{a.bpm:.0f}/{b.bpm:.0f} BPM &bull; {html.escape(sr_txt)}</span>",
        "            </div>",
        "            <div class='hero-hl-box'>",
        "              <span class='hero-hl-k'>Key Alignment</span>",
        f"              <span class='hero-hl-v'>{html.escape(key_match_txt)}</span>",
        "            </div>",
        "          </div>",
        "          <div class='hero-matchup-strip'>",
        f"            <span class='matchup-pill'><span class='matchup-dot' style='background:var(--md-primary)'></span><span class='matchup-name' title='{safe_a_name}'>A: {safe_a_name}</span></span>",
        f"            <span class='matchup-pill'><span class='matchup-dot' style='background:var(--md-tertiary)'></span><span class='matchup-name' title='{safe_b_name}'>B: {safe_b_name}</span></span>",
        "          </div>",
        "        </header>",
        "        <div class='m3-kpi-grid'>",
        "          <div class='kpi-tile kpi-ring-tile'>",
        "            <div class='ring-wrap'>",
        f"              {hero_ring_svg}",
        f"              <span class='ring-pct'>{pct_a:.0f}%</span>",
        "            </div>",
        "            <div class='ring-meta'>",
        "              <span class='kpi-kicker'>Shared Audio</span>",
        f"              <span class='kpi-val'>{sec_a:.1f} s</span>",
        f"              <span class='kpi-sub'>{len(matches)} verified section(s) &bull; {pct_b:.0f}% of Song B</span>",
        "            </div>",
        "          </div>",
        "          <div class='kpi-tile'>",
        f"            {clover_primary_svg}",
        "            <span class='kpi-kicker'>Loudness Delta</span>",
        f"            <span class='kpi-val'>{html.escape(lufs_delta)}</span>",
        f"            <span class='kpi-sub'>{html.escape(lufs_hint)} (B vs A)</span>",
        "          </div>",
        "          <div class='kpi-tile'>",
        f"            {clover_tertiary_svg}",
        "            <span class='kpi-kicker'>Song B True Peak</span>",
        f"            <span class='kpi-val'>{b.true_peak_dbtp:.2f} dBTP</span>",
        f"            <span class='kpi-sub'><span class='m3-status-pill {tp_b_cls}'>{tp_b_lbl}</span></span>",
        "          </div>",
        "          <div class='kpi-tile'>",
        "            <span class='kpi-kicker'>Song B Phase</span>",
        f"            <span class='kpi-val'>{b.stereo.global_correlation:+.2f}</span>",
        f"            <span class='kpi-sub'><span class='m3-status-pill {corr_b_cls}'>{b.stereo.pct_negative_windows:.1f}% neg</span></span>",
        "          </div>",
        "          <div class='kpi-tile'>",
        "            <span class='kpi-kicker'>Dynamic Punch</span>",
        f"            <span class='kpi-val'>{html.escape(crest_delta)}</span>",
        f"            <span class='kpi-sub'>Crest: {a.crest_factor_db:.1f} &rarr; {b.crest_factor_db:.1f} dB</span>",
        "          </div>",
        "        </div>",
        "      </section>",
        "      <section class='grid' id='sec-tracks'>",
        _render_html_track_card("Song A", "A", a, mode, "role-a"),
        _render_html_track_card("Song B", "B", b, mode, "role-b"),
        "      </section>",
        "      <div class='m3-analytics-grid'>",
        "        <div class='m3-section-wrap' id='sec-mix'>",
        "        <details open>",
        f"          <summary>{mix_title}</summary>",
        "          <div class='section-body'>",
        "            <table>",
        "              <thead><tr><th>Metric</th><th>Song A</th><th>Song B</th><th>Delta (B vs A)</th></tr></thead>",
        "              <tbody>",
        f"                <tr><td data-label='Metric'>Loudness</td><td data-label='Song A' class='mono'>{html.escape(_fmt_opt(a.lufs, 'LUFS'))}</td><td data-label='Song B' class='mono'>{html.escape(_fmt_opt(b.lufs, 'LUFS'))}</td><td data-label='Delta' class='mono'>{lufs_delta_cell}</td></tr>",
        f"                <tr><td data-label='Metric'>{col_range}</td><td data-label='Song A' class='mono'>{html.escape(_fmt_opt(a.lra, 'LU'))}</td><td data-label='Song B' class='mono'>{html.escape(_fmt_opt(b.lra, 'LU'))}</td><td data-label='Delta' class='mono'>{html.escape(lra_delta)}</td></tr>",
        f"                <tr><td data-label='Metric'>{col_punch}</td><td data-label='Song A' class='mono'>{a.crest_factor_db:.2f} dB</td><td data-label='Song B' class='mono'>{b.crest_factor_db:.2f} dB</td><td data-label='Delta' class='mono'>{crest_delta}</td></tr>",
        f"                <tr><td data-label='Metric'>Sample Peak</td><td data-label='Song A' class='mono'>{a.sample_peak_dbfs:.2f} dBFS</td><td data-label='Song B' class='mono'>{b.sample_peak_dbfs:.2f} dBFS</td><td data-label='Delta' class='mono'>{sp_delta}</td></tr>",
        f"                <tr><td data-label='Metric'>True Peak</td><td data-label='Song A' class='mono'>{a.true_peak_dbtp:.2f} dBTP</td><td data-label='Song B' class='mono'>{b.true_peak_dbtp:.2f} dBTP</td><td data-label='Delta' class='mono'>{tp_delta}</td></tr>",
        f"                <tr><td data-label='Metric'>Stereo Correlation</td><td data-label='Song A' class='mono'>{a.stereo.global_correlation:+.2f}</td><td data-label='Song B' class='mono'>{b.stereo.global_correlation:+.2f}</td><td data-label='Delta' class='mono'>{corr_delta}</td></tr>",
        f"                <tr><td data-label='Metric'>{col_ms}</td><td data-label='Song A' class='mono'>{html.escape(ms_a_txt)}</td><td data-label='Song B' class='mono'>{html.escape(ms_b_txt)}</td><td data-label='Delta' class='mono'>{html.escape(ms_delta)}</td></tr>",
        "              </tbody>",
        "            </table>",
    ]

    if mode == "precise":
        alerts: List[str] = []
        if b.sample_peak_dbfs > 0.0:
            alerts.append("<div class='alert-pill badge-red'><span class='badge badge-red'>ALERT</span> Decoded audio contains floating-point samples exceeding 0.0 dBFS.</div>")
        elif b.true_peak_dbtp > 0.0:
            alerts.append("<div class='alert-pill badge-yellow'><span class='badge badge-yellow'>WARNING</span> Inter-sample true-peak overshoot detected (&gt; 0.0 dBTP).</div>")
        if b.stereo.pct_negative_windows > 5.0:
            alerts.append(f"<div class='alert-pill badge-yellow'><span class='badge badge-yellow'>PHASE</span> {b.stereo.pct_negative_windows:.1f}% of active windows exhibit negative phase correlation.</div>")
        if alerts:
            html_lines.append("            <div class='alert-row'>" + "".join(alerts) + "</div>")

    if a.spectral_balance_db and b.spectral_balance_db:
        html_lines.append("            <div class='subhead-row'>")
        html_lines.append("              <h4 class='subhead'>4-Band Spectral Balance Shift</h4>")
        html_lines.append("              <span class='scale-legend'>-12 dB &larr; 0 dB &rarr; +12 dB</span>")
        html_lines.append("            </div>")
        html_lines.append("            <div class='m3-seg-list'>")
        for band_name in a.spectral_balance_db:
            if band_name in b.spectral_balance_db:
                delta_p = b.spectral_balance_db[band_name] - a.spectral_balance_db[band_name]
                mag_pct = min(50.0, (abs(delta_p) / 12.0) * 50.0)
                if delta_p >= 0.0:
                    left_pct = 50.0
                    fill_cls = "spectral-pos" if delta_p > 0.5 else "spectral-even"
                else:
                    left_pct = 50.0 - mag_pct
                    fill_cls = "spectral-neg" if delta_p < -0.5 else "spectral-even"
                html_lines.append("              <div class='m3-seg-item spectral-row'>")
                html_lines.append(f"                <span class='seg-k' style='color:var(--md-text)'>{html.escape(band_name)}</span>")
                html_lines.append("                <div class='spectral-track'>")
                html_lines.append("                  <div class='spectral-zero'></div>")
                html_lines.append(f"                  <div class='spectral-fill {fill_cls}' style='left:{left_pct:.2f}%;width:{max(1.5, mag_pct):.2f}%'></div>")
                html_lines.append("                </div>")
                html_lines.append(f"                <span class='seg-v mono'>{delta_p:+.1f} dB</span>")
                html_lines.append("              </div>")
        html_lines.append("            </div>")

    html_lines.extend([
        "          </div>",
        "        </details>",
        "        </div>",
        "        <div class='m3-section-wrap' id='sec-arrangement'>",
        "        <details open>",
        "          <summary>Arrangement Overview (Click to collapse/expand)</summary>",
        "          <div class='section-body'>",
        "            <div class='cov-grid'>",
        "              <div class='cov-card'>",
        f"                <div><strong>Song A in Song B:</strong> <span class='mono'>{sec_a:.1f} s ({pct_a:.1f}% of Song A)</span></div>",
        f"                {wavy_a_svg}",
        "              </div>",
        "              <div class='cov-card'>",
        f"                <div><strong>Song B in Song A:</strong> <span class='mono'>{sec_b:.1f} s ({pct_b:.1f}% of Song B)</span></div>",
        f"                {wavy_b_svg}",
        "              </div>",
        "            </div>",
        "            <div class='timeline-box'>",
        "              <div class='timeline-row'>",
        f"                <div class='timeline-meta'><span>Song A Timeline</span><span class='mono'>{fmt_time(a.duration)}</span></div>",
        f"                <div class='timeline-track'>{timeline_a_html}</div>",
        "              </div>",
        "              <div class='timeline-row'>",
        f"                <div class='timeline-meta'><span>Song B Timeline</span><span class='mono'>{fmt_time(b.duration)}</span></div>",
        f"                <div class='timeline-track'>{timeline_b_html}</div>",
        "              </div>",
        "              <div class='timeline-footer'>",
        "                <div class='legend'>",
        "                  <span class='legend-item'><span class='dot' style='background:var(--md-primary)'></span>Shared Audio</span>",
        "                  <span class='legend-item'><span class='dot' style='background:var(--md-warn)'></span>Cut from Song A</span>",
        "                  <span class='legend-item'><span class='dot' style='background:var(--md-ok)'></span>New in Song B</span>",
        "                </div>",
        "                <div class='timeline-inspector' id='timelineInspector'>Hover or tap any timeline block to inspect timestamps</div>",
        "              </div>",
        "            </div>",
    ])

    show_gaps_a = bool(gaps_a and (not matches or pct_a < 99.0))
    show_gaps_b = bool(gaps_b and (not matches or pct_b < 99.0))
    if show_gaps_a or show_gaps_b:
        html_lines.append("            <div class='gap-lists'>")
        if show_gaps_a:
            html_lines.append("              <div class='gap-box'>")
            html_lines.append("                <h4 style='color:var(--md-warn)'>Cut from Song A (missing in Song B):</h4>")
            html_lines.append("                <div class='m3-seg-list'>")
            for s, e in gaps_a:
                html_lines.append(
                    f"                  <div class='m3-seg-item' style='background:var(--md-surf-high)'><span class='mono'>{fmt_time(s)} - {fmt_time(e)}</span><span class='m3-status-pill chip-warn'>{e - s:.1f} s</span></div>"
                )
            html_lines.append("                </div>")
            html_lines.append("              </div>")
        if show_gaps_b:
            html_lines.append("              <div class='gap-box'>")
            html_lines.append("                <h4 style='color:var(--md-ok)'>New in Song B (added / extended):</h4>")
            html_lines.append("                <div class='m3-seg-list'>")
            for s, e in gaps_b:
                html_lines.append(
                    f"                  <div class='m3-seg-item' style='background:var(--md-surf-high)'><span class='mono'>{fmt_time(s)} - {fmt_time(e)}</span><span class='m3-status-pill chip-ok'>{e - s:.1f} s</span></div>"
                )
            html_lines.append("                </div>")
            html_lines.append("              </div>")
        html_lines.append("            </div>")

    html_lines.append("          </div>")
    html_lines.append("        </details>")
    html_lines.append("        </div>")
    html_lines.append("      </div>")

    section_count = len(matches)
    html_lines.append("      <div class='m3-section-wrap' id='sec-sections'>")
    html_lines.append("      <details open>")
    html_lines.append(f"        <summary>Shared Sections ({section_count} detected &bull; Click to collapse/expand)</summary>")
    html_lines.append("        <div class='section-body'>")

    if not matches:
        html_lines.append("          <p style='margin:0;color:var(--md-text-muted)'>No shared musical snippets detected above threshold.</p>")
    else:
        col_len = "Length" if mode == "simple" else "Duration"
        col_comp = "Match Score" if mode == "simple" else "Composite"
        col_harm = "Melody Match" if mode == "simple" else "Harmonic"
        col_timb = "Tone Match" if mode == "simple" else "Timbral"
        html_lines.append("          <div class='sections-toolbar'>")
        html_lines.append("            <div class='m3-btn-group' role='group' aria-label='Filter sections'>")
        html_lines.append("              <button type='button' class='m3-group-btn is-selected' onclick=\"filterSnippets('all', this)\">All</button>")
        html_lines.append("              <button type='button' class='m3-group-btn' onclick=\"filterSnippets('high', this)\">&ge; 90% match</button>")
        html_lines.append("            </div>")
        html_lines.append("            <div class='m3-btn-group' role='group' aria-label='Sort sections'>")
        html_lines.append("              <button type='button' class='m3-group-btn is-selected' onclick=\"sortSnippets('time', this)\">Timeline</button>")
        html_lines.append("              <button type='button' class='m3-group-btn' onclick=\"sortSnippets('score', this)\">Similarity</button>")
        html_lines.append("              <button type='button' class='m3-group-btn' onclick=\"sortSnippets('duration', this)\">Longest</button>")
        html_lines.append("            </div>")
        html_lines.append("          </div>")
        html_lines.append("          <table>")
        html_lines.append(f"            <thead><tr><th>Song A</th><th>Song B</th><th>{col_len}</th><th>{col_comp}</th><th>{col_harm}</th><th>{col_timb}</th></tr></thead>")
        html_lines.append("            <tbody id='snippetsTableBody'>")
        for idx, m in enumerate(matches):
            comp_val = m.composite_similarity * 100
            harm_val = m.harmonic_similarity * 100
            timb_val = m.timbral_similarity * 100
            badge_cls = "badge-green" if comp_val >= 90.0 else "badge-yellow"
            speed_badge = f" <span class='m3-chip mono'>{m.speed_ratio:.2f}x</span>" if abs(m.speed_ratio - 1.0) >= 0.01 else ""
            html_lines.append(
                f"              <tr data-index='{idx}' data-score='{comp_val:.2f}' data-duration='{m.duration_a:.2f}'>"
            )
            html_lines.append(f"                <td data-label='Song A' class='mono'>{fmt_time(m.a_start)} - {fmt_time(m.a_end)}</td>")
            html_lines.append(f"                <td data-label='Song B' class='mono'>{fmt_time(m.b_start)} - {fmt_time(m.b_end)}</td>")
            html_lines.append(f"                <td data-label='{col_len}' class='mono'>{m.duration_a:.1f}s{speed_badge}</td>")
            html_lines.append(f"                <td data-label='{col_comp}'><span class='badge {badge_cls}'>{comp_val:.1f}%</span></td>")
            html_lines.append(
                f"                <td data-label='{col_harm}'><div class='mini-match-cell'><div class='mini-match-track'><div class='mini-match-fill' style='width:{min(100.0, max(0.0, harm_val)):.1f}%'></div></div><span class='mono'>{harm_val:.1f}%</span></div></td>"
            )
            html_lines.append(
                f"                <td data-label='{col_timb}'><div class='mini-match-cell'><div class='mini-match-track'><div class='mini-match-fill' style='width:{min(100.0, max(0.0, timb_val)):.1f}%'></div></div><span class='mono'>{timb_val:.1f}%</span></div></td>"
            )
            html_lines.append("              </tr>")
        html_lines.append("            </tbody>")
        html_lines.append("          </table>")

    html_lines.extend([
        "        </div>",
        "      </details>",
        "      </div>",
        "    </main>",
        "  </div>",
        "  <nav class='m3-mobile-dock' aria-label='Quick section dock'>",
        "    <a href='#top'>Top</a>",
        "    <a href='#sec-tracks'>Tracks</a>",
        "    <a href='#sec-mix'>Mix</a>",
        "    <a href='#sec-arrangement'>Edit</a>",
        "    <a href='#sec-sections'>Clips</a>",
        "  </nav>",
        "  <div class='m3-snackbar' id='m3Snackbar' role='status' aria-live='polite'></div>",
        "  <script>",
        "    var snackTimer = null;",
        "    function showSnackbar(msg) {",
        "      var el = document.getElementById('m3Snackbar');",
        "      if (!el) return;",
        "      el.textContent = msg;",
        "      el.classList.add('is-visible');",
        "      clearTimeout(snackTimer);",
        "      snackTimer = setTimeout(function () { el.classList.remove('is-visible'); }, 2200);",
        "    }",
        "    function toggleAllDetails(openState) {",
        "      document.querySelectorAll('details').forEach(function (el) { el.open = openState; });",
        "      showSnackbar(openState ? 'Expanded all sections' : 'Collapsed all sections');",
        "    }",
        "    function toggleTheme() {",
        "      var root = document.documentElement;",
        "      var btn = document.getElementById('themeToggle');",
        "      var next = root.getAttribute('data-theme') === 'dark' ? 'light' : 'dark';",
        "      root.setAttribute('data-theme', next);",
        "      btn.textContent = next === 'dark' ? 'Light mode' : 'Dark mode';",
        "      try { localStorage.setItem('audiodelta_theme', next); } catch (e) {}",
        "      showSnackbar('Switched to ' + next + ' mode');",
        "    }",
        "    function setSeed(seed, btn) {",
        "      document.documentElement.setAttribute('data-seed', seed);",
        "      document.querySelectorAll('[data-seed].m3-group-btn').forEach(function (el) {",
        "        el.classList.remove('is-selected');",
        "      });",
        "      if (btn) btn.classList.add('is-selected');",
        "      try { localStorage.setItem('audiodelta_seed', seed); } catch (e) {}",
        "      showSnackbar('Palette: ' + seed.charAt(0).toUpperCase() + seed.slice(1));",
        "    }",
        "    function filterSnippets(mode, btn) {",
        "      var body = document.getElementById('snippetsTableBody');",
        "      if (!body) return;",
        "      btn.parentElement.querySelectorAll('.m3-group-btn').forEach(function (el) { el.classList.remove('is-selected'); });",
        "      btn.classList.add('is-selected');",
        "      body.querySelectorAll('tr').forEach(function (row) {",
        "        var score = parseFloat(row.getAttribute('data-score') || '0');",
        "        row.style.display = (mode === 'high' && score < 90.0) ? 'none' : '';",
        "      });",
        "    }",
        "    function sortSnippets(by, btn) {",
        "      var body = document.getElementById('snippetsTableBody');",
        "      if (!body) return;",
        "      btn.parentElement.querySelectorAll('.m3-group-btn').forEach(function (el) { el.classList.remove('is-selected'); });",
        "      btn.classList.add('is-selected');",
        "      var rows = Array.prototype.slice.call(body.querySelectorAll('tr'));",
        "      rows.sort(function (a, b) {",
        "        if (by === 'score') return parseFloat(b.getAttribute('data-score')) - parseFloat(a.getAttribute('data-score'));",
        "        if (by === 'duration') return parseFloat(b.getAttribute('data-duration')) - parseFloat(a.getAttribute('data-duration'));",
        "        return parseInt(a.getAttribute('data-index'), 10) - parseInt(b.getAttribute('data-index'), 10);",
        "      });",
        "      rows.forEach(function (r) { body.appendChild(r); });",
        "    }",
        "    (function initInteractiveReport() {",
        "      try {",
        "        var savedTheme = localStorage.getItem('audiodelta_theme');",
        "        if (savedTheme === 'light' || savedTheme === 'dark') {",
        "          document.documentElement.setAttribute('data-theme', savedTheme);",
        "          var tBtn = document.getElementById('themeToggle');",
        "          if (tBtn) tBtn.textContent = savedTheme === 'dark' ? 'Light mode' : 'Dark mode';",
        "        }",
        "        var savedSeed = localStorage.getItem('audiodelta_seed');",
        "        if (savedSeed) {",
        "          var sBtn = document.querySelector(\"[data-seed='\" + savedSeed + \"'].m3-group-btn\");",
        "          if (sBtn) {",
        "            document.documentElement.setAttribute('data-seed', savedSeed);",
        "            document.querySelectorAll('[data-seed].m3-group-btn').forEach(function (el) { el.classList.remove('is-selected'); });",
        "            sBtn.classList.add('is-selected');",
        "          }",
        "        }",
        "      } catch (e) {}",
        "      var inspector = document.getElementById('timelineInspector');",
        "      if (inspector) {",
        "        function updateInspector(seg) {",
        "          var trk = seg.getAttribute('data-track') || '';",
        "          var kind = seg.getAttribute('data-kind') || '';",
        "          var rng = seg.getAttribute('data-range') || '';",
        "          var dur = seg.getAttribute('data-dur') || '';",
        "          var cls = seg.getAttribute('data-cls') || '';",
        "          var pillCls = cls === 'seg-cut' ? 'chip-warn' : (cls === 'seg-added' ? 'chip-ok' : 'chip-neutral');",
        "          inspector.textContent = '';",
        "          var badge = document.createElement('span');",
        "          badge.className = 'm3-status-pill ' + pillCls;",
        "          badge.textContent = trk + ' \u2022 ' + kind;",
        "          var txt = document.createElement('span');",
        "          txt.className = 'mono';",
        "          txt.textContent = rng + ' (' + dur + ')';",
        "          inspector.appendChild(badge);",
        "          inspector.appendChild(txt);",
        "        }",
        "        document.querySelectorAll('.timeline-seg').forEach(function (seg) {",
        "          seg.addEventListener('mouseenter', function () { updateInspector(seg); });",
        "          seg.addEventListener('click', function () { updateInspector(seg); });",
        "          seg.addEventListener('focus', function () { updateInspector(seg); });",
        "        });",
        "      }",
        "      document.querySelectorAll('.rail-item, .m3-nav-link, .m3-mobile-dock a').forEach(function (link) {",
        "        link.addEventListener('click', function () {",
        "          if (link.classList.contains('rail-item')) {",
        "            document.querySelectorAll('.rail-item').forEach(function (r) { r.classList.remove('is-active'); });",
        "            link.classList.add('is-active');",
        "          }",
        "          var targetId = (link.getAttribute('href') || '').replace('#', '');",
        "          var wrap = targetId ? document.getElementById(targetId) : null;",
        "          if (wrap) {",
        "            var det = wrap.querySelector('details');",
        "            if (det) det.open = true;",
        "          }",
        "        });",
        "      });",
        "    })();",
        "  </script>",
        "</body>",
        "</html>",
    ])

    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text("\n".join(html_lines), encoding="utf-8")
    if auto_open:
        try:
            webbrowser.open(output_path.resolve().as_uri())
        except Exception:
            pass


def print_full_report(
    a: TrackAnalysis,
    b: TrackAnalysis,
    matches: List[MatchedSnippet],
    mode: str = "precise",
    use_color: bool = True
) -> None:
    """Prints the complete comparison report with intuitive wording and vibrant coloring."""
    print_track_card("SONG A", a, mode=mode, use_color=use_color)
    print_track_card("SONG B", b, mode=mode, use_color=use_color)
    print_mix_deltas(a, b, mode=mode, use_color=use_color)
    print_snippet_report(a, b, matches, mode=mode, use_color=use_color)