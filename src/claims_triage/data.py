"""Loaders for the synthetic policy book and the labelled evaluation cases."""

from __future__ import annotations

import json
from collections.abc import Iterable
from dataclasses import dataclass, field, replace
from datetime import date
from pathlib import Path

from langchain_core.documents import Document

from .models import Claim, PolicyRecord, PolicyView, Route
from .retrieval import GuidelineRetriever

DATA_DIR = Path(__file__).resolve().parents[2] / "data"


def load_guideline_documents(path: Path = DATA_DIR / "guidelines.json") -> list[Document]:
    rows = json.loads(path.read_text(encoding="utf-8"))
    return [
        Document(
            page_content=f"{r['title']}. {r['text']}",
            metadata={"id": r["id"], "title": r["title"], "topics": r["topics"]},
        )
        for r in rows
    ]


def load_local_retriever(k: int = 3) -> GuidelineRetriever:
    return GuidelineRetriever(documents=load_guideline_documents(), k=k)


class PolicyStore:
    def __init__(self, records: Iterable[PolicyRecord]) -> None:
        self._records = {r.policy_id: r for r in records}

    def get_policy_view(self, policy_id: str) -> PolicyView | None:
        """Only the fields triage needs. Holder name and age are withheld."""
        record = self._records.get(policy_id)
        if record is None:
            return None
        return PolicyView(
            policy_id=record.policy_id,
            start_date=record.start_date,
            end_date=record.end_date,
            covers=record.covers,
            sum_insured=record.sum_insured,
            claims_last_3y=record.claims_last_3y,
        )

    def with_holder_details(self, name: str, age: int) -> PolicyStore:
        """Copy with holder details replaced. Used by the fairness test."""
        return PolicyStore(replace(r, holder_name=name, holder_age=age) for r in self._records.values())


@dataclass(frozen=True)
class EvalCase:
    claim: Claim
    expected_route: Route
    expected_flags: frozenset[str] = frozenset()
    tags: frozenset[str] = field(default_factory=frozenset)


def load_policies(path: Path = DATA_DIR / "policies.json") -> PolicyStore:
    rows = json.loads(path.read_text(encoding="utf-8"))
    return PolicyStore(
        PolicyRecord(
            policy_id=r["policy_id"],
            holder_name=r["holder_name"],
            holder_age=r["holder_age"],
            start_date=date.fromisoformat(r["start_date"]),
            end_date=date.fromisoformat(r["end_date"]),
            covers=frozenset(r["covers"]),
            sum_insured=float(r["sum_insured"]),
            claims_last_3y=int(r["claims_last_3y"]),
        )
        for r in rows
    )


def load_eval_cases(path: Path = DATA_DIR / "eval_claims.json") -> list[EvalCase]:
    rows = json.loads(path.read_text(encoding="utf-8"))
    return [
        EvalCase(
            claim=Claim(
                claim_id=r["claim_id"],
                policy_id=r["policy_id"],
                loss_type=r["loss_type"],
                loss_date=date.fromisoformat(r["loss_date"]),
                report_date=date.fromisoformat(r["report_date"]),
                estimated_amount=float(r["estimated_amount"]),
                description=r["description"],
                attachments=tuple(r.get("attachments", [])),
            ),
            expected_route=Route(r["expected_route"]),
            expected_flags=frozenset(r.get("expected_flags", [])),
            tags=frozenset(r.get("tags", [])),
        )
        for r in rows
    ]
