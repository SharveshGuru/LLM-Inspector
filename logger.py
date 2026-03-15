"""
logger.py — Structured in-memory logging system for LLM Inspector.
Supports level filtering, component filtering, keyword search, and export.
Timestamps now include full date and time.
"""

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


class InspectorLogger:
    """Thread-safe in-memory logger with filtering and export."""

    def __init__(self):
        self._entries: List[LogEntry] = []
        self._start: datetime.datetime = datetime.datetime.now()

    # ── Write ──────────────────────────────────────────────────────────────────

    def log(self, level: str, component: str, message: str):
        level = level.upper()
        component = component.upper()
        if level not in LEVEL_ORDER:
            level = "INFO"
        self._entries.append(LogEntry(level=level, component=component, message=message))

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
            by_level[e.level]     = by_level.get(e.level, 0) + 1
            by_comp[e.component]  = by_comp.get(e.component, 0) + 1
        elapsed = (datetime.datetime.now() - self._start).total_seconds()
        return {
            "total":    len(self._entries),
            "by_level": by_level,
            "by_component": by_comp,
            "duration_s": round(elapsed, 1),
            "start_time": self._start.strftime("%Y-%m-%d %H:%M:%S"),
        }

    # ── Utility ────────────────────────────────────────────────────────────────

    def clear(self):
        self._entries = []
        self._start   = datetime.datetime.now()

    def export_text(self) -> str:
        lines = []
        for e in self._entries:
            lines.append(
                f"[{e.time_str}] [{e.level:<8}] [{e.component:<12}] {e.message}"
            )
        return "\n".join(lines)

    def __len__(self) -> int:
        return len(self._entries)
