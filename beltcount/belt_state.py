"""Belt state machine with Schmitt-trigger hysteresis and downtime tracking."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Literal

import numpy as np

from beltcount.config import StateConfig

BeltState = Literal["RUNNING", "SLOW", "STOPPED", "REVERSED", "UNKNOWN"]


@dataclass
class StateTransition:
    """State change event emitted when belt state transitions."""

    t: float
    prev_state: BeltState
    new_state: BeltState
    prev_duration_s: float


@dataclass
class StateOutput:
    """Per-frame belt state machine output."""

    state: BeltState
    v_nom: float
    is_stopped: bool
    transition: StateTransition | None = None
    stop_durations: list[tuple[float, float]] = field(default_factory=list)


class BeltStateMachine:
    """Hysteresis state machine: RUNNING / SLOW / STOPPED / REVERSED / UNKNOWN."""

    def __init__(self, cfg: StateConfig | None = None, v_nominal: float | None = None) -> None:
        self.cfg = cfg or StateConfig()
        self._fixed_v_nom = v_nominal
        self._v_nom: float | None = float(v_nominal) if v_nominal is not None else None
        self._warmup_samples: list[float] = []
        self._warmup_time_s: float = 0.0
        self._warmup_done: bool = v_nominal is not None

        self.state: BeltState = "RUNNING"
        self._state_start_t: float = 0.0
        self._initialized: bool = False
        self._prev_t: float | None = None

        self._stop_enter_dur: float = 0.0
        self._stop_exit_dur: float = 0.0
        self._rev_enter_dur: float = 0.0
        self._rev_exit_dur: float = 0.0
        self.stops: list[tuple[float, float]] = []

    def _update_v_nom(self, v: float, dt: float, conf: float) -> float:
        """Estimate or return nominal forward/abs belt speed."""
        if self._warmup_done and self._v_nom is not None:
            return self._v_nom
        if conf >= self.cfg.min_conf and abs(v) > 0.05:
            self._warmup_samples.append(abs(v))
            self._warmup_time_s += dt
            if self._warmup_time_s >= self.cfg.warmup_s and len(self._warmup_samples) >= 5:
                self._v_nom = float(np.median(self._warmup_samples))
                self._warmup_done = True
            elif len(self._warmup_samples) >= 3:
                self._v_nom = float(np.median(self._warmup_samples))
        return self._v_nom if self._v_nom is not None else max(abs(v), 0.25)

    def _transition(self, new_state: BeltState, t: float) -> StateTransition | None:
        if new_state == self.state:
            return None
        prev = self.state
        dur = max(0.0, t - self._state_start_t)
        if prev == "STOPPED":
            self.stops.append((self._state_start_t, t))
        self.state = new_state
        self._state_start_t = t
        if new_state in ("STOPPED", "UNKNOWN"):
            self._stop_enter_dur = 0.0
        if new_state != "STOPPED":
            self._stop_exit_dur = 0.0
        if new_state in ("REVERSED", "UNKNOWN"):
            self._rev_enter_dur = 0.0
        if new_state != "REVERSED":
            self._rev_exit_dur = 0.0
        return StateTransition(t=t, prev_state=prev, new_state=new_state, prev_duration_s=dur)

    def _accumulate(self, cond: bool, timer: float, dt: float) -> float:
        return timer + dt if cond else 0.0

    def _step_state(self, t: float, dt: float, v_belt: float, v_inst: float, v_nom: float) -> StateTransition | None:
        """Evaluate state transitions given smoothed and instantaneous velocities."""
        abs_v = abs(v_inst)
        if self.state == "UNKNOWN":
            target: BeltState = "RUNNING" if abs_v >= self.cfg.slow_ratio * v_nom else "SLOW"
            if v_inst < -self.cfg.reversed_enter_ratio * v_nom:
                target = "REVERSED"
            elif abs_v < self.cfg.stopped_enter_ratio * v_nom:
                target = "STOPPED"
            return self._transition(target, t)
        if self.state == "STOPPED":
            self._stop_exit_dur = self._accumulate(abs_v > self.cfg.stopped_exit_ratio * v_nom, self._stop_exit_dur, dt)
            if self._stop_exit_dur + 1e-9 >= self.cfg.stopped_exit_s:
                if v_inst < -self.cfg.reversed_enter_ratio * v_nom:
                    return self._transition("REVERSED", t)
                return self._transition("SLOW" if abs_v < self.cfg.slow_ratio * v_nom else "RUNNING", t)
            return None
        if self.state == "REVERSED":
            self._stop_enter_dur = self._accumulate(abs_v < self.cfg.stopped_enter_ratio * v_nom, self._stop_enter_dur, dt)
            self._rev_exit_dur = self._accumulate(v_inst >= -0.05 * v_nom, self._rev_exit_dur, dt)
            if self._stop_enter_dur + 1e-9 >= self.cfg.stopped_enter_s:
                return self._transition("STOPPED", t)
            if self._rev_exit_dur + 1e-9 >= self.cfg.stopped_exit_s and v_inst > self.cfg.stopped_exit_ratio * v_nom:
                return self._transition("SLOW" if v_inst < self.cfg.slow_ratio * v_nom else "RUNNING", t)
            return None
        self._stop_enter_dur = self._accumulate(abs_v < self.cfg.stopped_enter_ratio * v_nom, self._stop_enter_dur, dt)
        self._rev_enter_dur = self._accumulate(v_inst < -self.cfg.reversed_enter_ratio * v_nom, self._rev_enter_dur, dt)
        if self._stop_enter_dur + 1e-9 >= self.cfg.stopped_enter_s:
            return self._transition("STOPPED", t)
        if self._rev_enter_dur + 1e-9 >= self.cfg.reversed_enter_s:
            return self._transition("REVERSED", t)
        return self._transition("SLOW" if abs(v_belt) < self.cfg.slow_ratio * v_nom else "RUNNING", t)

    def step(
        self,
        t: float,
        v_belt: float,
        conf: float,
        source: str = "LK",
        v_raw: float | None = None,
    ) -> StateOutput:
        """Advance state machine by one frame.

        Uses smoothed v_belt for v_nom estimation and v_inst (v_raw when provided)
        for Schmitt hysteresis triggers so filter decay does not double-lag stop latency.
        """
        if not self._initialized:
            self._initialized = True
            self._state_start_t = t
            self._prev_t = t
            v_nom = self._update_v_nom(v_belt, 0.0, conf)
            return StateOutput(state=self.state, v_nom=v_nom, is_stopped=False)

        dt = max(0.0, t - (self._prev_t if self._prev_t is not None else t))
        self._prev_t = t
        v_nom = self._update_v_nom(v_belt, dt, conf)

        if source != "INIT" and conf < self.cfg.min_conf:
            tr = self._transition("UNKNOWN", t)
            return StateOutput(state=self.state, v_nom=v_nom, is_stopped=False, transition=tr, stop_durations=self.stops)

        v_inst = float(v_raw) if v_raw is not None else float(v_belt)
        tr = self._step_state(t, dt, v_belt, v_inst, v_nom)
        return StateOutput(
            state=self.state,
            v_nom=v_nom,
            is_stopped=(self.state == "STOPPED"),
            transition=tr,
            stop_durations=self.stops,
        )
