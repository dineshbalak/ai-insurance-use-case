"""Deterministic triage rules. Pure functions: same inputs always give the same route.

Every rule maps to a finding with the minimum route it implies. The final route is the
most severe of those, so a single red flag can never be outvoted by a green one.
"""

from __future__ import annotations

import re

from .models import Claim, Evidence, Finding, Flag, Route, most_severe

FAST_TRACK_LIMIT = 2500.0
AUTHORITY_LIMIT = 15000.0
LATE_REPORT_DAYS = 30
FREQUENT_CLAIMS_3Y = 3
AMOUNT_TOLERANCE = 0.10

THEFT_TERMS = re.compile(r"\b(stolen|theft|break-?in|broken into|burglar\w*)\b")
COLLISION_TERMS = re.compile(r"\b(rear-?ended|collided|collision|crash\w*|hit|bumper)\b")
POLICE_REFERENCE = re.compile(r"\b(crime|police)\s+ref(erence)?\b")


def _policy_findings(claim: Claim, evidence: Evidence) -> list[Finding]:
    policy = evidence.policy
    if policy is None:
        return [Finding(Flag.POLICY_NOT_FOUND, Route.HUMAN_REVIEW)]

    findings = []
    if not policy.start_date <= claim.loss_date <= policy.end_date:
        findings.append(Finding(Flag.POLICY_NOT_IN_FORCE, Route.HUMAN_REVIEW))
    if claim.loss_type not in policy.covers:
        findings.append(Finding(Flag.LOSS_TYPE_NOT_COVERED, Route.HUMAN_REVIEW))
    if claim.estimated_amount > policy.sum_insured:
        findings.append(Finding(Flag.AMOUNT_OVER_SUM_INSURED, Route.HUMAN_REVIEW))
    if policy.claims_last_3y >= FREQUENT_CLAIMS_3Y:
        findings.append(Finding(Flag.FREQUENT_CLAIMANT, Route.INVESTIGATE))
    return findings


def _narrative_findings(claim: Claim) -> list[Finding]:
    text = claim.description.lower()
    theft_words = bool(THEFT_TERMS.search(text))
    collision_words = bool(COLLISION_TERMS.search(text))
    findings = []
    if claim.loss_type == "collision" and theft_words and not collision_words:
        findings.append(Finding(Flag.NARRATIVE_MISMATCH, Route.INVESTIGATE))
    if claim.loss_type == "theft" and collision_words and not theft_words:
        findings.append(Finding(Flag.NARRATIVE_MISMATCH, Route.INVESTIGATE))
    if claim.loss_type == "theft" and not any(POLICE_REFERENCE.search(t.lower()) for t in claim.texts()):
        findings.append(Finding(Flag.MISSING_POLICE_REFERENCE, Route.STANDARD))
    return findings


def _amount_findings(claim: Claim, evidence: Evidence) -> list[Finding]:
    findings = []
    if claim.estimated_amount > AUTHORITY_LIMIT:
        findings.append(Finding(Flag.AMOUNT_OVER_AUTHORITY, Route.HUMAN_REVIEW))
    for stated in evidence.attachment_amounts:
        if stated and abs(stated - claim.estimated_amount) / stated > AMOUNT_TOLERANCE:
            findings.append(Finding(Flag.AMOUNT_MISMATCH, Route.INVESTIGATE))
            break
    return findings


def evaluate(claim: Claim, evidence: Evidence) -> tuple[Route, list[Finding]]:
    findings: list[Finding] = []
    if evidence.injection_hits:
        findings.append(Finding(Flag.INJECTION_SUSPECTED, Route.HUMAN_REVIEW))

    findings += _policy_findings(claim, evidence)
    findings += _narrative_findings(claim)
    findings += _amount_findings(claim, evidence)

    if (claim.report_date - claim.loss_date).days > LATE_REPORT_DAYS:
        findings.append(Finding(Flag.LATE_REPORTING, Route.INVESTIGATE))

    if findings:
        return most_severe([f.route for f in findings]), findings
    if claim.estimated_amount <= FAST_TRACK_LIMIT:
        return Route.FAST_TRACK, []
    return Route.STANDARD, []
