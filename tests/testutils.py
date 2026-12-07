"""
Unit tests and edge cases for time formatting, interval subtraction, progress bars, colors,
and C-level stderr suppression.
"""

import io
import os
import sys
import pytest
from core.utils import (
    Colors,
    ProgressBar,
    ansi_ljust,
    c_corr,
    c_delta,
    c_num,
    c_pct,
    c_peak,
    colorize,
    fmt_time,
    should_use_color,
    subtract_intervals,
    suppress_c_stderr,
    visible_len,
)


def test_fmt_time_zero():
    assert fmt_time(0.0) == "00:00.00"


def test_fmt_time_negative():
    assert fmt_time(-5.2) == "00:00.00"


def test_fmt_time_seconds_and_centiseconds():
    assert fmt_time(45.678) == "00:45.68"
    assert fmt_time(9.05) == "00:09.05"


def test_fmt_time_minutes():
    assert fmt_time(60.0) == "01:00.00"
    assert fmt_time(125.45) == "02:05.45"
    assert fmt_time(3605.20) == "60:05.20"


def test_subtract_intervals_empty_claimed():
    candidate = (10.0, 20.0)
    assert subtract_intervals(candidate, []) == [(10.0, 20.0)]


def test_subtract_intervals_no_overlap():
    candidate = (10.0, 20.0)
    claimed = [(0.0, 5.0), (25.0, 30.0)]
    assert subtract_intervals(candidate, claimed) == [(10.0, 20.0)]


def test_subtract_intervals_head_overlap():
    candidate = (10.0, 20.0)
    claimed = [(5.0, 14.0)]
    result = subtract_intervals(candidate, claimed)
    assert len(result) == 1
    assert result[0] == (14.0, 20.0)


def test_subtract_intervals_tail_overlap():
    candidate = (10.0, 20.0)
    claimed = [(18.0, 25.0)]
    result = subtract_intervals(candidate, claimed)
    assert len(result) == 1
    assert result[0] == (10.0, 18.0)


def test_subtract_intervals_middle_split():
    candidate = (10.0, 20.0)
    claimed = [(13.0, 16.0)]
    result = subtract_intervals(candidate, claimed)
    assert len(result) == 2
    assert result[0] == (10.0, 13.0)
    assert result[1] == (16.0, 20.0)


def test_subtract_intervals_completely_claimed():
    candidate = (10.0, 20.0)
    claimed = [(5.0, 25.0)]
    assert subtract_intervals(candidate, claimed) == []


def test_subtract_intervals_multiple_claimed():
    candidate = (0.0, 100.0)
    claimed = [(10.0, 20.0), (30.0, 40.0), (80.0, 95.0)]
    result = subtract_intervals(candidate, claimed)
    expected = [
        (0.0, 10.0),
        (20.0, 30.0),
        (40.0, 80.0),
        (95.0, 100.0)
    ]
    assert result == expected


def test_subtract_intervals_discards_sub_threshold():
    candidate = (10.0, 20.0)
    claimed = [(10.0, 19.96)]
    assert subtract_intervals(candidate, claimed) == []


def test_progress_bar_non_tty():
    stream = io.StringIO()
    pb = ProgressBar(total=10, prefix="Test", length=20, file=stream)
    pb.update(5)
    pb.finish()
    assert stream.getvalue() == ""


def test_progress_bar_tty():
    class MockTTYStream(io.StringIO):
        def isatty(self):
            return True

    stream = MockTTYStream()
    pb = ProgressBar(total=10, prefix="Processing", length=10, file=stream)
    pb.update(5, suffix="working with a long descriptive suffix")
    val = stream.getvalue()
    assert "\rProcessing [" in val
    assert "50.0%" in val
    assert "working with a long descriptive suffix" in val

    pb.update(10)
    pb.finish(message="Done")
    final_val = stream.getvalue()
    assert "Done\n" in final_val
    assert pb._last_len == 0


def test_visible_len_and_ansi_ljust():
    plain = "-14.0 LUFS"
    colored = f"{Colors.BOLD_YELLOW}-14.0{Colors.RESET} {Colors.DIM}LUFS{Colors.RESET}"
    assert visible_len(colored) == len(plain) == 10
    padded_colored = ansi_ljust(colored, 18)
    padded_plain = ansi_ljust(plain, 18)
    assert visible_len(padded_colored) == 18
    assert visible_len(padded_plain) == 18
    assert padded_colored.endswith(" " * 8)


def test_colorize_enabled_and_disabled():
    assert colorize("Hello", Colors.GREEN, enabled=True) == f"{Colors.GREEN}Hello{Colors.RESET}"
    assert colorize("Hello", Colors.GREEN, enabled=False) == "Hello"
    assert colorize("Hello", "", enabled=True) == "Hello"


def test_color_helpers():
    assert c_num("124.0", enabled=True) == f"{Colors.BOLD_YELLOW}124.0{Colors.RESET}"
    assert c_num("124.0", enabled=False) == "124.0"

    assert c_peak(0.5, enabled=True) == f"{Colors.BOLD_RED}0.50 dB{Colors.RESET}"
    assert c_peak(-0.5, enabled=True) == f"{Colors.BOLD_YELLOW}-0.50 dB{Colors.RESET}"
    assert c_peak(-3.0, enabled=True) == f"{Colors.BOLD_GREEN}-3.00 dB{Colors.RESET}"
    assert c_peak(0.5, enabled=False) == "0.50 dB"

    assert c_corr(0.95, enabled=True) == f"{Colors.BOLD_GREEN}+0.95{Colors.RESET}"
    assert c_corr(0.50, enabled=True) == f"{Colors.BOLD_YELLOW}+0.50{Colors.RESET}"
    assert c_corr(-0.20, enabled=True) == f"{Colors.BOLD_RED}-0.20{Colors.RESET}"

    assert c_delta(2.0, "dB", enabled=True) == f"{Colors.BOLD_GREEN}+2.0 dB{Colors.RESET}"
    assert c_delta(-2.0, "dB", enabled=True) == f"{Colors.BOLD_YELLOW}-2.0 dB{Colors.RESET}"

    assert c_pct(95.0, enabled=True) == f"{Colors.BOLD_GREEN}95.0%{Colors.RESET}"
    assert c_pct(80.0, enabled=True) == f"{Colors.BOLD_YELLOW}80.0%{Colors.RESET}"
    assert c_pct(60.0, enabled=True) == f"{Colors.CYAN}60.0%{Colors.RESET}"


def test_should_use_color():
    class DummyTTY:
        def isatty(self):
            return True

    class DummyNonTTY:
        def isatty(self):
            return False

    assert should_use_color(force_color=True) is True
    assert should_use_color(force_color=False) is False
    assert should_use_color(file=DummyTTY()) is True
    assert should_use_color(file=DummyNonTTY()) is False

    os.environ["NO_COLOR"] = "1"
    try:
        assert should_use_color(file=DummyTTY()) is False
    finally:
        os.environ.pop("NO_COLOR", None)


def test_suppress_c_stderr():
    with suppress_c_stderr():
        try:
            os.write(2, b"silenced message\n")
        except Exception:
            pass


def test_suppress_c_stderr_with_none_or_custom_stderr(monkeypatch):
    monkeypatch.setattr(sys, "stderr", None)
    with suppress_c_stderr():
        try:
            os.write(2, b"silenced message with None stderr\n")
        except Exception:
            pass


def test_suppress_c_stderr_exception_propagation():
    class CustomCallerError(Exception):
        pass

    with pytest.raises(CustomCallerError):
        with suppress_c_stderr():
            raise CustomCallerError("caller error must propagate without generator error")


def test_suppress_c_stderr_setup_failure_cleanup(monkeypatch):
    closed_fds = []
    real_close = os.close

    def mock_close(fd):
        closed_fds.append(fd)
        real_close(fd)

    def mock_open(*args, **kwargs):
        raise OSError("mock open error")

    monkeypatch.setattr(sys.stderr, "fileno", lambda: 2)
    monkeypatch.setattr(os, "close", mock_close)
    monkeypatch.setattr(os, "open", mock_open)

    with suppress_c_stderr():
        pass

    assert len(closed_fds) >= 1


def test_suppress_c_stderr_setup_failure_after_open(monkeypatch):
    closed_fds = []
    real_close = os.close
    real_dup2 = os.dup2
    raised = False

    def mock_close(fd):
        closed_fds.append(fd)
        real_close(fd)

    def mock_dup2(oldfd, newfd, *args, **kwargs):
        nonlocal raised
        if newfd == 2 and not raised:
            raised = True
            raise OSError("mock dup2 error")
        return real_dup2(oldfd, newfd, *args, **kwargs)

    monkeypatch.setattr(sys.stderr, "fileno", lambda: 2)
    monkeypatch.setattr(os, "close", mock_close)
    monkeypatch.setattr(os, "dup2", mock_dup2)

    with suppress_c_stderr():
        pass

    assert raised
    assert len(closed_fds) >= 2