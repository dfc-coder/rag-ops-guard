"""In-memory sustained-signal monitoring; no infrastructure writes or background jobs."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Literal, TypedDict
from uuid import uuid4

from pydantic import BaseModel, Field

from rag_ops_guard.sre.observation import Snapshot
from rag_ops_guard.sre.telemetry import SignalState

Transition = Literal["opened", "updated", "resolved", "none"]


class MonitorEvent(TypedDict):
    incident_id: str | None
    transition: Transition
    incident_open: bool
    confirmed_findings: list[str]
    signals: dict[str, SignalState]
    abnormal_streaks: dict[str, int]
    recovery_streak: int


class WatchSettings(BaseModel):
    interval_seconds: int = Field(default=120, ge=15, le=3600)
    confirm_cycles: int = Field(default=3, ge=1, le=20)
    recover_cycles: int = Field(default=2, ge=1, le=20)
    cycles: int | None = Field(default=None, ge=1, le=100000)


@dataclass
class Monitor:
    """An incident is one confirmed episode for the explicitly selected workload."""

    settings: WatchSettings
    _streaks: dict[str, int] = field(default_factory=dict, init=False)
    _incident: str | None = field(default=None, init=False)
    _confirmed: set[str] = field(default_factory=set, init=False)
    _recovery: int = field(default=0, init=False)

    def update(self, snapshot: Snapshot) -> MonitorEvent:
        signals = snapshot.signals
        # Evidence gaps and normal observations reset pending abnormal streaks.
        self._streaks = {
            name: min(self._streaks.get(name, 0) + 1, self.settings.confirm_cycles)
            for name, state in signals.items()
            if state == "abnormal"
        }
        confirmed = {
            name for name, count in self._streaks.items() if count >= self.settings.confirm_cycles
        }
        transition: Transition = "none"
        incident = self._incident
        if self._incident is None:
            if confirmed:
                incident = self._incident = str(uuid4())
                self._confirmed = confirmed.copy()
                transition = "opened"
        else:
            added = confirmed - self._confirmed
            if added:
                self._confirmed.update(added)
                transition = "updated"

            # Resolve only after complete, consecutive normal observations.
            # A missing source, low HTTP volume, or another abnormal signal cannot close it.
            if snapshot.complete_and_normal:
                self._recovery += 1
            else:
                self._recovery = 0
            if self._recovery >= self.settings.recover_cycles:
                transition = "resolved"

        report: MonitorEvent = {
            "incident_id": incident,
            "transition": transition,
            "incident_open": self._incident is not None and transition != "resolved",
            "confirmed_findings": sorted(self._confirmed),
            "signals": signals,
            "abnormal_streaks": dict(self._streaks),
            "recovery_streak": self._recovery,
        }
        if transition == "resolved":
            self._incident = None
            self._confirmed.clear()
            self._recovery = 0
        return report
