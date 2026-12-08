from dataclasses import replace
from datetime import date

from claims_triage.models import Claim, Evidence, Flag, PolicyView, Route
from claims_triage.rules import evaluate

POLICY = PolicyView(
    policy_id="POL-T",
    start_date=date(2025, 1, 1),
    end_date=date(2026, 12, 31),
    covers=frozenset({"collision", "theft"}),
    sum_insured=30000,
    claims_last_3y=0,
)


def make_claim(**overrides) -> Claim:
    base = dict(
        claim_id="T1", policy_id="POL-T", loss_type="collision",
        loss_date=date(2026, 5, 10), report_date=date(2026, 5, 11),
        estimated_amount=1000, description="Rear-ended at lights.",
    )
    base.update(overrides)
    return Claim(**base)


def run(claim: Claim, **evidence_overrides):
    evidence = Evidence(
        policy=evidence_overrides.get("policy", POLICY),
        injection_hits=evidence_overrides.get("injection_hits", ()),
        attachment_amounts=evidence_overrides.get("attachment_amounts", ()),
    )
    return evaluate(claim, evidence)


def test_amount_at_fast_track_limit_is_fast_tracked_and_one_cent_over_is_not():
    assert run(make_claim(estimated_amount=2500))[0] == Route.FAST_TRACK
    assert run(make_claim(estimated_amount=2500.01))[0] == Route.STANDARD


def test_loss_on_final_day_of_cover_is_in_force_and_next_day_is_not():
    assert run(make_claim(loss_date=date(2026, 12, 31)))[0] != Route.HUMAN_REVIEW
    route, findings = run(make_claim(loss_date=date(2027, 1, 1)))
    assert route == Route.HUMAN_REVIEW
    assert Flag.POLICY_NOT_IN_FORCE in {f.flag for f in findings}


def test_most_severe_finding_wins_over_a_milder_one():
    # Frequent claimant (INVESTIGATE) plus injection (HUMAN_REVIEW) must give HUMAN_REVIEW.
    frequent = replace(POLICY, claims_last_3y=3)
    route, _ = run(make_claim(), policy=frequent, injection_hits=("pattern",))
    assert route == Route.HUMAN_REVIEW


def test_document_total_within_tolerance_is_not_a_mismatch_but_beyond_it_is():
    assert run(make_claim(estimated_amount=1000), attachment_amounts=(1050,))[0] == Route.FAST_TRACK
    route, findings = run(make_claim(estimated_amount=1000), attachment_amounts=(1200,))
    assert route == Route.INVESTIGATE
    assert Flag.AMOUNT_MISMATCH in {f.flag for f in findings}


def test_theft_with_police_reference_in_attachment_is_not_flagged():
    claim = make_claim(loss_type="theft", description="Radio stolen.",
                       attachments=("Police reference 2026-1234",))
    assert run(claim)[0] == Route.FAST_TRACK
