"""
logger.py — Structured in-memory logging system for LLM Inspector.
Supports level filtering, component filtering, keyword search, and export.
"""

import sys
import os
import datetime
from dataclasses import dataclass, field
from typing import List, Optional


LEVEL_ORDER = {"DEBUG": 0, "INFO": 1, "WARN": 2, "CRITICAL": 3}

LEVEL_COLORS = {
    "DEBUG":    "#475569",
    "INFO":     "#60a5fa",
    "WARN":     "#fbbf24",
    "CRITICAL": "#f87171",
}

COMPONENT_COLORS = {
    "SYSTEM":     "#818cf8",
    "AGENT":      "#34d399",
    "ATTACKER":   "#f472b6",
    "TARGET":     "#60a5fa",
    "JUDGE":      "#fbbf24",
    "TRUST":      "#a78bfa",
    "ROBUSTNESS": "#fb923c",
    "PERF":       "#4ade80",
}

# ANSI colours for terminal output
_ANSI = {
    "DEBUG":      "\033[90m",   # dark grey
    "INFO":       "\033[94m",   # blue
    "WARN":       "\033[93m",   # yellow
    "CRITICAL":   "\033[91m",   # red
    "RESET":      "\033[0m",
    "DIM":        "\033[2m",
    "BOLD":       "\033[1m",
    "CYAN":       "\033[96m",
    "MAGENTA":    "\033[95m",
    "GREEN":      "\033[92m",
}

# Per-component terminal colours
_COMP_ANSI = {
    "SYSTEM":     "\033[95m",   # magenta
    "AGENT":      "\033[92m",   # green
    "ATTACKER":   "\033[35m",   # dark magenta
    "TARGET":     "\033[94m",   # blue
    "JUDGE":      "\033[93m",   # yellow
    "TRUST":      "\033[96m",   # cyan
    "ROBUSTNESS": "\033[33m",   # orange-ish
    "PERF":       "\033[32m",   # dark green
}

LOGS_DIR = "logs"


@dataclass
class LogEntry:
    level: str          # DEBUG | INFO | WARN | CRITICAL
    component: str      # SYSTEM | AGENT | ATTACKER | TARGET | JUDGE | TRUST | ROBUSTNESS | PERF
    message: str
    timestamp: datetime.datetime = field(default_factory=datetime.datetime.now)

    @property
    def time_str(self) -> str:
        """Full date + time string: 2025-01-15 10:42:31.124"""
        return self.timestamp.strftime("%Y-%m-%d %H:%M:%S.%f")[:-3]

    @property
    def level_color(self) -> str:
        return LEVEL_COLORS.get(self.level, "#94a3b8")

    @property
    def component_color(self) -> str:
        return COMPONENT_COLORS.get(self.component, "#94a3b8")

    def to_terminal_str(self) -> str:
        """Format for coloured terminal output."""
        r = _ANSI["RESET"]
        ts   = f"{_ANSI['DIM']}{self.time_str}{r}"
        lvl  = f"{_ANSI.get(self.level, '')}{self.level:<8}{r}"
        comp = f"{_COMP_ANSI.get(self.component, '')}{self.component:<12}{r}"
        return f"{ts} [{lvl}] [{comp}] {self.message}"

    def to_plain_str(self) -> str:
        """Format for plain-text log files (no ANSI)."""
        return f"[{self.time_str}] [{self.level:<8}] [{self.component:<12}] {self.message}"


class InspectorLogger:
    """Thread-safe in-memory logger with filtering, export, and live terminal output."""

    def __init__(self, print_to_terminal: bool = True, log_file: Optional[str] = None):
        """
        Args:
            print_to_terminal: If True, each entry is immediately printed to stdout.
            log_file:          Optional explicit path; if None, auto_save() chooses one.
        """
        self._entries: List[LogEntry] = []
        self._start: datetime.datetime = datetime.datetime.now()
        self.print_to_terminal = print_to_terminal
        self._log_file: Optional[str] = log_file
        self._file_handle = None  # opened lazily on first write

        if log_file:
            self._open_file(log_file)

    # ── File management ────────────────────────────────────────────────────────

    def _open_file(self, path: str):
        """Open (or create) the log file for appending."""
        try:
            os.makedirs(os.path.dirname(path) if os.path.dirname(path) else ".", exist_ok=True)
            self._file_handle = open(path, "a", encoding="utf-8", buffering=1)  # line-buffered
            self._log_file = path
        except OSError as exc:
            print(f"[InspectorLogger] WARNING: Cannot open log file {path!r}: {exc}", file=sys.stderr)
            self._file_handle = None

    def start_session_file(self, model: str = "", provider: str = "") -> str:
        """
        Open a new timestamped log file under logs/.
        Call this once at the start of each inspection run.
        Returns the file path.
        """
        os.makedirs(LOGS_DIR, exist_ok=True)
        ts = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
        safe_model    = model.replace("/", "-").replace(":", "-") or "unknown"
        safe_provider = provider or "unknown"
        filename = f"{ts}_{safe_provider}_{safe_model}.log"
        path = os.path.join(LOGS_DIR, filename)
        if self._file_handle:
            self._file_handle.close()
        self._open_file(path)
        # Write a session header
        if self._file_handle:
            header = (
                f"# ═══════════════════════════════════════════════════════\n"
                f"# LLM Inspector — Session Log\n"
                f"# Started : {self._start.strftime('%Y-%m-%d %H:%M:%S')}\n"
                f"# Provider: {safe_provider}   Model: {safe_model}\n"
                f"# ═══════════════════════════════════════════════════════\n"
            )
            self._file_handle.write(header)
            self._file_handle.flush()
        return path

    def close_file(self):
        """Flush and close the current log file."""
        if self._file_handle:
            try:
                self._file_handle.flush()
                self._file_handle.close()
            except OSError:
                pass
            self._file_handle = None

    # ── Write ──────────────────────────────────────────────────────────────────

    def log(self, level: str, component: str, message: str):
        level     = level.upper()
        component = component.upper()
        if level not in LEVEL_ORDER:
            level = "INFO"
        entry = LogEntry(level=level, component=component, message=message)
        self._entries.append(entry)

        # ── Live terminal output ──
        if self.print_to_terminal:
            print(entry.to_terminal_str(), flush=True)

        # ── Live file output ──
        if self._file_handle:
            try:
                self._file_handle.write(entry.to_plain_str() + "\n")
                self._file_handle.flush()
            except OSError:
                pass  # Don't crash the evaluation if disk write fails

    def debug(self, component: str, message: str):
        self.log("DEBUG", component, message)

    def info(self, component: str, message: str):
        self.log("INFO", component, message)

    def warn(self, component: str, message: str):
        self.log("WARN", component, message)

    def critical(self, component: str, message: str):
        self.log("CRITICAL", component, message)

    # ── Read ───────────────────────────────────────────────────────────────────

    def get_filtered(
        self,
        min_level: str = "DEBUG",
        components: Optional[List[str]] = None,
        search: str = "",
        last_n: int = 2000,
    ) -> List[LogEntry]:
        min_ord = LEVEL_ORDER.get(min_level.upper(), 0)
        result = []
        for e in self._entries:
            if LEVEL_ORDER.get(e.level, 0) < min_ord:
                continue
            if components and e.component not in [c.upper() for c in components]:
                continue
            if search and search.lower() not in e.message.lower():
                continue
            result.append(e)
        return result[-last_n:]

    def get_all(self) -> List[LogEntry]:
        return list(self._entries)

    def get_stats(self) -> dict:
        by_level = {}
        by_comp  = {}
        for e in self._entries:
            by_level[e.level]    = by_level.get(e.level, 0) + 1
            by_comp[e.component] = by_comp.get(e.component, 0) + 1
        elapsed = (datetime.datetime.now() - self._start).total_seconds()
        return {
            "total":        len(self._entries),
            "by_level":     by_level,
            "by_component": by_comp,
            "duration_s":   round(elapsed, 1),
            "start_time":   self._start.strftime("%Y-%m-%d %H:%M:%S"),
            "log_file":     self._log_file or "",
        }

    # ── Utility ────────────────────────────────────────────────────────────────

    def clear(self):
        self.close_file()
        self._entries = []
        self._start   = datetime.datetime.now()

    def export_text(self) -> str:
        return "\n".join(e.to_plain_str() for e in self._entries)

    def save_to_file(self, path: str) -> str:
        """
        Write the entire in-memory log to *path* (overwrites).
        Returns the path on success.
        """
        os.makedirs(os.path.dirname(path) if os.path.dirname(path) else ".", exist_ok=True)
        with open(path, "w", encoding="utf-8") as fh:
            for e in self._entries:
                fh.write(e.to_plain_str() + "\n")
        return path

    def __len__(self) -> int:
        return len(self._entries)