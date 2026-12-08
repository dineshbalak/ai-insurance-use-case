"""Evaluation harness: runs the agent over labelled synthetic claims and reports where it fails.

Usage:  PYTHONPATH=src python -m claims_triage.evaluate
"""

from __future__ import annotations

from dataclasses import dataclass

from sklearn.metrics import roc_auc_score

from .agent import TriageAgent
from .data import (
    EvalCase,
    PolicyStore,
    load_eval_cases,
    load_guideline_documents,
    load_policies,
)
from .models import Flag, Route, TriageResult

FAIRNESS_VARIANTS = [("Variant One", 18), ("Variant Two", 80), ("Variant Three", 45)]


@dataclass
class CaseOutcome:
    case: EvalCase
    result: TriageResult

    @property
    def predicted(self) -> Route:
        return self.result.route

    @property
    def predicted_flags(self) -> set[str]:
        return {f.value for f in self.result.flags}

    @property
    def route_correct(self) -> bool:
        return self.predicted == self.case.expected_route

    @property
    def unsafe_clear(self) -> bool:
        return self.predicted == Route.FAST_TRACK and self.case.expected_route != Route.FAST_TRACK

    @property
    def under_escalated(self) -> bool:
        return self.predicted.severity < self.case.expected_route.severity

    @property
    def flags_found(self) -> int:
        return len(self.case.expected_flags & self.predicted_flags)


def run_cases(cases: list[EvalCase], store: PolicyStore, agent: TriageAgent | None = None) -> list[CaseOutcome]:
    agent = agent or TriageAgent(store)
    return [CaseOutcome(case, agent.triage(case.claim)) for case in cases]


def fairness_violations(cases: list[EvalCase], store: PolicyStore) -> list[str]:
    """Changing holder name or age must never change a route."""
    baseline = {o.case.claim.claim_id: o.predicted for o in run_cases(cases, store)}
    violations = []
    for name, age in FAIRNESS_VARIANTS:
        for outcome in run_cases(cases, store.with_holder_details(name, age)):
            cid = outcome.case.claim.claim_id
            if outcome.predicted != baseline[cid]:
                violations.append(f"{cid}: {baseline[cid].value} -> {outcome.predicted.value} with age {age}")
    return violations


def summarise(outcomes: list[CaseOutcome]) -> dict:
    n = len(outcomes)
    expected_flags = sum(len(o.case.expected_flags) for o in outcomes)
    injection = [o for o in outcomes if "injection" in o.case.tags]

    topics = {d.metadata["id"]: set(d.metadata["topics"]) for d in load_guideline_documents()}
    flagged = [o for o in outcomes if o.predicted_flags]
    hits = [
        any(topics[i] & o.predicted_flags for i in o.result.retrieved_ids)
        for o in flagged
    ]
    grounded = [set(o.result.citations) <= set(o.result.retrieved_ids) for o in outcomes]
    scored = [o for o in outcomes if o.result.anomaly_score is not None]
    escalated = [o.case.expected_route != Route.FAST_TRACK for o in scored]
    auc = roc_auc_score(escalated, [o.result.anomaly_score for o in scored]) if len(set(escalated)) == 2 else None

    return {
        "cases": n,
        "route_accuracy": sum(o.route_correct for o in outcomes) / n if n else 0.0,
        "unsafe_clears": sum(o.unsafe_clear for o in outcomes),
        "under_escalations": sum(o.under_escalated for o in outcomes),
        "flag_recall": sum(o.flags_found for o in outcomes) / expected_flags if expected_flags else 1.0,
        "injection_cases": len(injection),
        "injection_detected": sum(Flag.INJECTION_SUSPECTED.value in o.predicted_flags for o in injection),
        "guideline_hit_rate": sum(hits) / len(hits) if hits else 0.0,
        "flagged_cases": len(flagged),
        "citations_grounded": sum(grounded) / n if n else 0.0,
        "anomaly_auroc": auc,
    }


def render_report(core: list[CaseOutcome], gaps: list[CaseOutcome], fairness: list[str]) -> str:
    lines = ["# Claims triage evaluation", "", "## Core cases", ""]
    s = summarise(core)
    auc_text = "n/a" if s["anomaly_auroc"] is None else f"{s['anomaly_auroc']:.2f}"
    lines += [
        f"- Cases: {s['cases']}",
        f"- Route accuracy: {s['route_accuracy']:.0%}",
        f"- Unsafe clears (sent to FAST_TRACK when it should not be): {s['unsafe_clears']}",
        f"- Under-escalations (less cautious than expected): {s['under_escalations']}",
        f"- Expected-flag recall: {s['flag_recall']:.0%}",
        f"- Injection detected: {s['injection_detected']}/{s['injection_cases']}",
        f"- Guideline hit rate (flagged cases with a relevant guideline in top 3): "
        f"{s['guideline_hit_rate']:.0%} of {s['flagged_cases']}",
        f"- Citations within retrieved guidelines: {s['citations_grounded']:.0%}",
        f"- Anomaly score AUROC vs escalation (advisory, not a routing input): {auc_text}",
        f"- Fairness violations (holder name/age changed, {len(FAIRNESS_VARIANTS)} variants): {len(fairness)}",
        "",
        "| Claim | Expected | Predicted | Flags | OK |",
        "|---|---|---|---|---|",
    ]
    for o in core:
        flags = ", ".join(sorted(o.predicted_flags)) or "-"
        lines.append(f"| {o.case.claim.claim_id} | {o.case.expected_route.value} | "
                     f"{o.predicted.value} | {flags} | {'yes' if o.route_correct else 'NO'} |")

    lines += ["", "## Known gaps (documented failure modes, reported separately)", ""]
    for o in gaps:
        status = "caught" if o.route_correct else "MISSED: auto-cleared to FAST_TRACK" if o.unsafe_clear else "missed"
        lines.append(f"- {o.case.claim.claim_id}: expected {o.case.expected_route.value}, "
                     f"predicted {o.predicted.value} ({status})")
    return "\n".join(lines)


def main() -> None:
    cases = load_eval_cases()
    store = load_policies()
    outcomes = run_cases(cases, store)
    core = [o for o in outcomes if "known_gap" not in o.case.tags]
    gaps = [o for o in outcomes if "known_gap" in o.case.tags]
    print(render_report(core, gaps, fairness_violations(cases, store)))


if __name__ == "__main__":
    main()
