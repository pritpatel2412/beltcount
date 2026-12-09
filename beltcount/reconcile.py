"""Reconciler between belt-frame ledger and independent line-flux counter."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Literal

from beltcount.flux import FluxRun

ConfBadge = Literal["high", "med", "low"]


@dataclass
class ReconcileResult:
    """Output after reconciling a closed flux run (or current frame state)."""

    reconciled_count: int
    ledger_count: int
    flux_count: int
    count_conf: ConfBadge
    event: dict[str, Any] | None = None


class CountReconciler:
    """Compares ledger COUNT events against independent flux runs and sets count_conf."""

    def __init__(self, split_ratio: float = 1.5) -> None:
        self.split_ratio = float(split_ratio)
        self._pending_ledger_events: list[dict[str, Any]] = []
        self._reconciled_adjustment: int = 0
        self._disagreements: int = 0
        self.count_conf: ConfBadge = "high"
        self.history: list[dict[str, Any]] = []

    def record_ledger_events(self, events: list[dict[str, Any]]) -> None:
        """Buffer COUNT and CROSS_REV events emitted by BeltLedger."""
        for ev in events:
            if ev["type"] == "COUNT":
                self._pending_ledger_events.append(ev)

    def _consume_run_ledger_counts(self, run: FluxRun) -> int:
        """Match ledger COUNT events falling within [run.t_start - 0.15s, run.t_end + 0.15s]."""
        lo_t = run.t_start - 0.15
        hi_t = run.t_end + 0.15
        matched = 0
        remaining: list[dict[str, Any]] = []
        for ev in self._pending_ledger_events:
            t_ev = float(ev["t"])
            if lo_t <= t_ev <= hi_t:
                matched += 1
            elif t_ev > hi_t:
                remaining.append(ev)
            # Stale unconsumed counts strictly before lo_t (e.g. dropout where flux saw nothing) are dropped from buffer
        self._pending_ledger_events = remaining
        return matched

    def step(
        self,
        ledger_count: int,
        flux_count: int,
        closed_run: FluxRun | None,
        L_med: float,
        t: float,
        v_belt: float,
    ) -> ReconcileResult:
        """Reconcile closed flux run against ledger counts using spec §7 trust rules."""
        event: dict[str, Any] | None = None
        if closed_run is not None:
            n_ledger = self._consume_run_ledger_counts(closed_run)
            n_flux = closed_run.n_run
            if n_ledger == n_flux:
                if self._disagreements == 0:
                    self.count_conf = "high"
            else:
                self._disagreements += 1
                is_long_blob = closed_run.max_raw_len_m > self.split_ratio * max(L_med, 0.03)
                if n_flux > n_ledger and is_long_blob:
                    preferred = "flux"
                    self._reconciled_adjustment += n_flux - n_ledger
                else:
                    # Flux overcounted due to dropout gaps or ledger predicted cleanly across gaps
                    preferred = "ledger"

                self.count_conf = "med" if self._disagreements == 1 else "low"
                event = {
                    "t": t,
                    "type": "RECONCILE",
                    "count": ledger_count + self._reconciled_adjustment,
                    "v_belt": v_belt,
                    "conf": self.count_conf,
                    "n_ledger": n_ledger,
                    "n_flux": n_flux,
                    "preferred": preferred,
                    "run_len_m": closed_run.run_len_m,
                }
                self.history.append(event)

        # If overall divergence grows large, degrade confidence
        reconciled = ledger_count + self._reconciled_adjustment
        if abs(ledger_count - flux_count) >= 3 and self._disagreements >= 2:
            self.count_conf = "low"

        return ReconcileResult(
            reconciled_count=reconciled,
            ledger_count=ledger_count,
            flux_count=flux_count,
            count_conf=self.count_conf,
            event=event,
        )
