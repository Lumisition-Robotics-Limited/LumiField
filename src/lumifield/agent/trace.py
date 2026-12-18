"""Structured JSONL execution trace recorder for agent workflow replay & evaluation."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from .protocol import TraceEvent


class TraceRecorder:
    """Append-only JSONL trace logger recording every agent decision, tool call, and issue."""

    def __init__(self, path: str | Path) -> None:
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.events: list[TraceEvent] = []
        self._step = 0
        # Start fresh trace file for each run
        self.path.write_text("", encoding="utf-8")

    def record(
        self,
        phase: str,
        kind: str,
        payload: dict[str, Any],
        *,
        latency_ms: float = 0.0,
        tokens_in: int = 0,
        tokens_out: int = 0,
    ) -> TraceEvent:
        self._step += 1
        ev = TraceEvent(
            step=self._step,
            phase=phase,
            kind=kind,
            payload=payload,
            latency_ms=round(float(latency_ms), 2),
            tokens_in=int(tokens_in),
            tokens_out=int(tokens_out),
        )
        self.events.append(ev)
        with self.path.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(ev.to_dict(), ensure_ascii=False) + "\n")
        return ev

    @property
    def total_tokens_in(self) -> int:
        return sum(e.tokens_in for e in self.events)

    @property
    def total_tokens_out(self) -> int:
        return sum(e.tokens_out for e in self.events)

    @staticmethod
    def load(path: str | Path) -> list[dict[str, Any]]:
        p = Path(path)
        if not p.is_file():
            return []
        rows: list[dict[str, Any]] = []
        for line in p.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if line:
                rows.append(json.loads(line))
        return rows
