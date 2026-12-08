"""Domain models for the motor claims triage agent."""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import date
from enum import Enum


class Route(str, Enum):
    """Where the agent sends a claim. The agent can route, never pay or deny."""

    FAST_TRACK = "FAST_TRACK"
    STANDARD = "STANDARD"
    INVESTIGATE = "INVESTIGATE"
    HUMAN_REVIEW = "HUMAN_REVIEW"

    @property
    def severity(self) -> int:
        return _SEVERITY[self]


_SEVERITY = {
    Route.FAST_TRACK: 0,
    Route.STANDARD: 1,
    Route.INVESTIGATE: 2,
    Route.HUMAN_REVIEW: 3,
}


def most_severe(routes: list[Route]) -> Route:
    """Combine routes so that the most cautious one always wins."""
    return max(routes, key=lambda r: r.severity)


class Flag(str, Enum):
    POLICY_NOT_FOUND = "POLICY_NOT_FOUND"
    POLICY_NOT_IN_FORCE = "POLICY_NOT_IN_FORCE"
    LOSS_TYPE_NOT_COVERED = "LOSS_TYPE_NOT_COVERED"
    AMOUNT_OVER_SUM_INSURED = "AMOUNT_OVER_SUM_INSURED"
    AMOUNT_OVER_AUTHORITY = "AMOUNT_OVER_AUTHORITY"
    AMOUNT_MISMATCH = "AMOUNT_MISMATCH"
    LATE_REPORTING = "LATE_REPORTING"
    FREQUENT_CLAIMANT = "FREQUENT_CLAIMANT"
    NARRATIVE_MISMATCH = "NARRATIVE_MISMATCH"
    MISSING_POLICE_REFERENCE = "MISSING_POLICE_REFERENCE"
    INJECTION_SUSPECTED = "INJECTION_SUSPECTED"


@dataclass(frozen=True)
class Finding:
    flag: Flag
    route: Route


@dataclass(frozen=True)
class PolicyRecord:
    """Full policy record as held by the policy system. Contains personal data."""

    policy_id: str
    holder_name: str
    holder_age: int
    start_date: date
    end_date: date
    covers: frozenset[str]
    sum_insured: float
    claims_last_3y: int


@dataclass(frozen=True)
class PolicyView:
    """The only policy data the agent may see: no holder name or age."""

    policy_id: str
    start_date: date
    end_date: date
    covers: frozenset[str]
    sum_insured: float
    claims_last_3y: int


@dataclass(frozen=True)
class Claim:
    claim_id: str
    policy_id: str
    loss_type: str
    loss_date: date
    report_date: date
    estimated_amount: float
    description: str
    attachments: tuple[str, ...] = ()

    def texts(self) -> list[str]:
        """All claimant-supplied text. Treated as untrusted data, never as instructions."""
        return [self.description, *self.attachments]


@dataclass(frozen=True)
class Evidence:
    """Facts gathered by the agent's tools, consumed by the deterministic rules."""

    policy: PolicyView | None
    injection_hits: tuple[str, ...]
    attachment_amounts: tuple[float, ...]


@dataclass
class TriageResult:
    claim_id: str
    route: Route
    findings: list[Finding] = field(default_factory=list)
    audit: list[dict] = field(default_factory=list)
    explanation: str = ""
    citations: tuple[str, ...] = ()
    retrieved_ids: tuple[str, ...] = ()
    anomaly_score: float | None = None

    @property
    def flags(self) -> set[Flag]:
        return {f.flag for f in self.findings}
