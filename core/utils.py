"""
Utility functions for time formatting, interval subtraction, progress bars, ANSI colors,
and OS-level C library stderr suppression.
"""

from contextlib import contextmanager
import os
import re
import sys
import threading
from typing import Generator, List, Optional, Tuple

if os.name == "nt":
    try:
        import ctypes
        import msvcrt as _msvcrt

        _kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
        # Windows STD_ERROR_HANDLE is (DWORD)-12 = 0xFFFFFFF4
        _STD_ERROR_HANDLE = 0xFFFFFFF4
    except Exception:
        _kernel32 = None
        _msvcrt = None
        _STD_ERROR_HANDLE = None
else:
    _kernel32 = None
    _msvcrt = None
    _STD_ERROR_HANDLE = None

_ANSI_ESCAPE_RE = re.compile(r"\033\[[0-9;]*m")


class Colors:
    """Standard ANSI color and style escape sequences."""
    RESET = "\033[0m"
    BOLD = "\033[1m"
    DIM = "\033[2m"
    RED = "\033[31m"
    GREEN = "\033[32m"
    YELLOW = "\033[33m"
    BLUE = "\033[34m"
    MAGENTA = "\033[35m"
    CYAN = "\033[36m"
    WHITE = "\033[37m"
    BOLD_RED = "\033[1;31m"
    BOLD_GREEN = "\033[1;32m"
    BOLD_YELLOW = "\033[1;33m"
    BOLD_BLUE = "\033[1;34m"
    BOLD_MAGENTA = "\033[1;35m"
    BOLD_CYAN = "\033[1;36m"
    BOLD_WHITE = "\033[1;37m"


def visible_len(text: str) -> int:
    """Returns the printable length of a string excluding ANSI escape sequences."""
    return len(_ANSI_ESCAPE_RE.sub("", text))


def ansi_ljust(text: str, width: int) -> str:
    """Left-justifies text to the specified visible width, ignoring ANSI escape codes."""
    pad = max(0, width - visible_len(text))
    return text + (" " * pad)


def should_use_color(file=sys.stdout, force_color: Optional[bool] = None) -> bool:
    """Determines whether ANSI color codes should be emitted based on TTY and environment."""
    if force_color is not None:
        return force_color
    if os.environ.get("NO_COLOR"):
        return False
    return hasattr(file, "isatty") and file.isatty()


def colorize(text: str, color_code: str, enabled: bool = True) -> str:
    """Wraps text with ANSI color codes when color is enabled."""
    if not enabled or not color_code:
        return text
    return f"{color_code}{text}{Colors.RESET}"


def c_num(value: str, color: str = Colors.BOLD_YELLOW, enabled: bool = True) -> str:
    """Colors numeric strings with bold contrast."""
    return colorize(value, color, enabled)


def c_peak(val: float, text: Optional[str] = None, enabled: bool = True) -> str:
    """Colors peak audio levels with red alert for clipping, yellow near ceiling, green safe."""
    str_val = f"{val:.2f} dB" if text is None else text
    if val > 0.0:
        return colorize(str_val, Colors.BOLD_RED, enabled)
    if val > -1.0:
        return colorize(str_val, Colors.BOLD_YELLOW, enabled)
    return colorize(str_val, Colors.BOLD_GREEN, enabled)


def c_corr(val: float, text: Optional[str] = None, enabled: bool = True) -> str:
    """Colors correlation numbers: green for healthy, yellow for narrow/dip, red for anti-phase."""
    str_val = f"{val:+.2f}" if text is None else text
    if val >= 0.75:
        return colorize(str_val, Colors.BOLD_GREEN, enabled)
    if val >= 0.20:
        return colorize(str_val, Colors.BOLD_YELLOW, enabled)
    return colorize(str_val, Colors.BOLD_RED, enabled)


def c_delta(val: float, unit: str = "dB", positive_good: bool = True, enabled: bool = True) -> str:
    """Colors delta shifts with green for positive enhancements and yellow/red for cuts."""
    str_val = f"{val:+.1f} {unit}".strip()
    if abs(val) <= 0.2:
        return colorize(str_val, Colors.DIM, enabled)
    if val > 0:
        col = Colors.BOLD_GREEN if positive_good else Colors.BOLD_YELLOW
    else:
        col = Colors.BOLD_YELLOW if positive_good else Colors.BOLD_GREEN
    return colorize(str_val, col, enabled)


def c_pct(val: float, enabled: bool = True) -> str:
    """Colors percentage values with green for high similarity and yellow/cyan for lower."""
    str_val = f"{val:.1f}%"
    if val >= 90.0:
        return colorize(str_val, Colors.BOLD_GREEN, enabled)
    if val >= 75.0:
        return colorize(str_val, Colors.BOLD_YELLOW, enabled)
    return colorize(str_val, Colors.CYAN, enabled)


_STDERR_LOCK = threading.RLock()
_STDERR_SUPPRESS_DEPTH = 0
_STDERR_TARGET_FD = 2
_STDERR_SAVED_FD = -1
_STDERR_OLD_WIN_HANDLE = None


@contextmanager
def suppress_c_stderr() -> Generator[None, None, None]:
    """
    Thread-safe, re-entrant context manager that temporarily suppresses low-level
    C library stderr output (such as libmpg123 / libsndfile ID3 parser messages).
    """
    global _STDERR_SUPPRESS_DEPTH, _STDERR_TARGET_FD, _STDERR_SAVED_FD, _STDERR_OLD_WIN_HANDLE

    entered = False
    with _STDERR_LOCK:
        if _STDERR_SUPPRESS_DEPTH > 0:
            _STDERR_SUPPRESS_DEPTH += 1
            entered = True
        else:
            target_fd = 2
            if sys.stderr is not None:
                try:
                    target_fd = sys.stderr.fileno()
                except Exception:
                    target_fd = 2
                try:
                    sys.stderr.flush()
                except Exception:
                    pass

            saved_fd = -1
            null_fd = -1
            redirected = False
            old_win_handle = None

            try:
                saved_fd = os.dup(target_fd)
                null_fd = os.open(os.devnull, os.O_WRONLY)

                if os.name == "nt" and _kernel32 is not None and _msvcrt is not None:
                    try:
                        old_win_handle = _kernel32.GetStdHandle(_STD_ERROR_HANDLE)
                    except Exception:
                        old_win_handle = None

                os.dup2(null_fd, target_fd)
                redirected = True

                if os.name == "nt" and _kernel32 is not None and _msvcrt is not None and old_win_handle is not None:
                    try:
                        devnull_win_handle = _msvcrt.get_osfhandle(target_fd)
                        _kernel32.SetStdHandle(_STD_ERROR_HANDLE, devnull_win_handle)
                    except Exception:
                        pass
            except Exception:
                if redirected:
                    try:
                        os.dup2(saved_fd, target_fd)
                    except Exception:
                        pass
                    redirected = False

                if old_win_handle is not None and os.name == "nt" and _kernel32 is not None:
                    try:
                        _kernel32.SetStdHandle(_STD_ERROR_HANDLE, old_win_handle)
                    except Exception:
                        pass
                    old_win_handle = None
            finally:
                if null_fd != -1:
                    try:
                        os.close(null_fd)
                    except Exception:
                        pass
                if not redirected and saved_fd != -1:
                    try:
                        os.close(saved_fd)
                    except Exception:
                        pass

            if redirected:
                _STDERR_TARGET_FD = target_fd
                _STDERR_SAVED_FD = saved_fd
                _STDERR_OLD_WIN_HANDLE = old_win_handle
                _STDERR_SUPPRESS_DEPTH = 1
                entered = True

    try:
        yield
    finally:
        if entered:
            with _STDERR_LOCK:
                _STDERR_SUPPRESS_DEPTH -= 1
                if _STDERR_SUPPRESS_DEPTH == 0:
                    if sys.stderr is not None:
                        try:
                            sys.stderr.flush()
                        except Exception:
                            pass
                    if _STDERR_OLD_WIN_HANDLE is not None and os.name == "nt" and _kernel32 is not None:
                        try:
                            _kernel32.SetStdHandle(_STD_ERROR_HANDLE, _STDERR_OLD_WIN_HANDLE)
                        except Exception:
                            pass
                    if _STDERR_SAVED_FD != -1:
                        try:
                            os.dup2(_STDERR_SAVED_FD, _STDERR_TARGET_FD)
                        except Exception:
                            pass
                        try:
                            os.close(_STDERR_SAVED_FD)
                        except Exception:
                            pass
                    _STDERR_SAVED_FD = -1
                    _STDERR_OLD_WIN_HANDLE = None


class ProgressBar:
    """
    Lightweight, dependency-free terminal progress bar with TTY auto-detection.
    """

    def __init__(
        self,
        total: int,
        prefix: str = "",
        length: int = 26,
        file=sys.stdout
    ) -> None:
        self.total = max(1, total)
        self.prefix = prefix
        self.length = length
        self.file = file
        self.is_tty = hasattr(file, "isatty") and file.isatty()
        self._last_len = 0

    def update(self, current: int, suffix: str = "") -> None:
        """Draws or refreshes the progress bar."""
        if not self.is_tty:
            return
        current = min(self.total, max(0, current))
        fraction = current / self.total
        filled = int(round(self.length * fraction))
        bar = "#" * filled + "-" * (self.length - filled)
        pct = fraction * 100.0
        content = f"{self.prefix} [{bar}] {pct:5.1f}% {suffix}".rstrip()
        pad = max(0, self._last_len - len(content))
        self._last_len = len(content)
        self.file.write(f"\r{content}{' ' * pad}")
        self.file.flush()

    def finish(self, message: str = "") -> None:
        """Clears the progress bar line or writes a completion message."""
        if not self.is_tty:
            return
        clear_len = max(self._last_len, self.length + len(self.prefix) + 25)
        self.file.write(f"\r{' ' * clear_len}\r")
        self._last_len = 0
        if message:
            self.file.write(f"{message}\n")
        self.file.flush()


def fmt_time(seconds: float) -> str:
    """Formats a duration in seconds into MM:SS.ss string format."""
    seconds = max(0.0, float(seconds))
    total_hundredths = int(round(seconds * 100))
    minutes = total_hundredths // 6000
    secs = (total_hundredths % 6000) / 100.0
    return f"{minutes:02d}:{secs:05.2f}"


def subtract_intervals(
    interval: Tuple[float, float],
    claimed: List[Tuple[float, float]]
) -> List[Tuple[float, float]]:
    """
    Subtracts a list of claimed disjoint intervals from a single candidate interval.
    Returns the remaining disjoint sub-intervals longer than 0.05 seconds.
    """
    remaining = [interval]
    for cs, ce in claimed:
        next_rem = []
        for rs, re in remaining:
            if ce <= rs or cs >= re:
                next_rem.append((rs, re))
            else:
                if cs > rs:
                    next_rem.append((rs, cs))
                if ce < re:
                    next_rem.append((ce, re))
        remaining = next_rem
        if not remaining:
            break
    return [iv for iv in remaining if (iv[1] - iv[0]) > 0.05]