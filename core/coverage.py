"""
Bipartite interval coverage allocation guaranteeing non-overlapping attribution.
"""

from typing import List, Tuple
from core.constants import EPS
from core.models import MatchedSnippet
from core.utils import subtract_intervals


def _merge_interval(
    claimed: List[Tuple[float, float]],
    new_iv: Tuple[float, float]
) -> List[Tuple[float, float]]:
    """Inserts a new interval and merges any overlapping/adjacent intervals."""
    claimed.append(new_iv)
    claimed.sort(key=lambda x: x[0])
    merged = [claimed[0]]
    for s, e in claimed[1:]:
        if s <= merged[-1][1]:
            merged[-1] = (merged[-1][0], max(merged[-1][1], e))
        else:
            merged.append((s, e))
    return merged


def compute_verified_coverage(
    a_dur: float,
    b_dur: float,
    matches: List[MatchedSnippet]
) -> Tuple[float, float, float, float, List[Tuple[float, float]], List[Tuple[float, float]]]:
    """
    Allocates structural coverage through analytic interval subtraction.
    Guarantees that mapped intervals in A and B are strictly mutual, non-overlapping,
    and verified without interpolating across gaps.
    """
    if not matches or a_dur <= 0 or b_dur <= 0:
        return 0.0, 0.0, 0.0, 0.0, [(0.0, max(0.0, a_dur))], [(0.0, max(0.0, b_dur))]

    claimed_a: List[Tuple[float, float]] = []
    claimed_b: List[Tuple[float, float]] = []

    sorted_matches = sorted(matches, key=lambda x: (x.composite_similarity * x.duration_a), reverse=True)

    for m in sorted_matches:
        if m.speed_ratio <= EPS:
            continue

        # speed_ratio = BPM_B / BPM_A, so 1 second in A maps to (1 / speed_ratio) seconds in B
        slope = 1.0 / m.speed_ratio

        a_s = max(0.0, m.a_start)
        a_e = min(a_dur, m.a_end)
        if a_e <= a_s:
            continue

        c = m.b_start - slope * m.a_start
        unclaimed_a = subtract_intervals((a_s, a_e), claimed_a)

        for ua_s, ua_e in unclaimed_a:
            ub_s = max(0.0, slope * ua_s + c)
            ub_e = min(b_dur, slope * ua_e + c)
            if ub_e <= ub_s:
                continue

            valid_b = subtract_intervals((ub_s, ub_e), claimed_b)

            for vb_s, vb_e in valid_b:
                va_s = max(0.0, (vb_s - c) / slope)
                va_e = min(a_dur, (vb_e - c) / slope)

                if (va_e - va_s) >= 0.5 and (vb_e - vb_s) >= 0.5:
                    claimed_a = _merge_interval(claimed_a, (va_s, va_e))
                    claimed_b = _merge_interval(claimed_b, (vb_s, vb_e))

    covered_sec_a = sum(e - s for s, e in claimed_a)
    covered_sec_b = sum(e - s for s, e in claimed_b)

    pct_a = min(100.0, (covered_sec_a / max(a_dur, EPS)) * 100.0)
    pct_b = min(100.0, (covered_sec_b / max(b_dur, EPS)) * 100.0)

    gaps_a = [g for g in subtract_intervals((0.0, a_dur), claimed_a) if (g[1] - g[0]) >= 1.5]
    gaps_b = [g for g in subtract_intervals((0.0, b_dur), claimed_b) if (g[1] - g[0]) >= 1.5]

    return covered_sec_a, covered_sec_b, pct_a, pct_b, gaps_a, gaps_b