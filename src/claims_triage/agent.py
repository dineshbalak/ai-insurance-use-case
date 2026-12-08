"""Claims triage agent: a LangGraph workflow with one allowlisted tool layer, the rules, retrieval and an explanation.

The route comes only from the deterministic rules. Retrieval grounds the handler note and the anomaly score
only orders the queue. The planner is fixed in code, so the PoC runs offline. In production an LLM could choose
the tool calls from the same allowlist; the rules would not change.
"""

from __future__ import annotations

import operator
import re
from typing import Annotated, Any, TypedDict

from langchain_core.documents import Document
from langgraph.graph import END, START, StateGraph

from .anomaly import default_scorer
from .data import PolicyStore, load_local_retriever
from .explain import Explainer
from .models import Claim, Evidence, Finding, PolicyView, Route, TriageResult
from .retrieval import build_query
from .rules import evaluate
from .security import scan_for_injection

_AMOUNT = re.compile(r"total[^\d\n$]{0,20}\$?\s*([\d,]+(?:\.\d{2})?)", re.IGNORECASE)


class UnknownToolError(PermissionError):
    pass


def extract_amounts(attachments: tuple[str, ...]) -> tuple[float, ...]:
    """Read 'Total: $x' figures from attached documents."""
    amounts = []
    for text in attachments:
        for match in _AMOUNT.finditer(text):
            amounts.append(float(match.group(1).replace(",", "")))
    return tuple(amounts)


class TriageState(TypedDict, total=False):
    claim: Claim
    audit: Annotated[list[dict], operator.add]
    injection_hits: tuple[str, ...]
    policy: PolicyView | None
    amounts: tuple[float, ...]
    route: Route
    findings: list[Finding]
    anomaly_score: float | None
    guidelines: list[Document]
    explanation: str
    citations: tuple[str, ...]


class TriageAgent:
    def __init__(
        self,
        store: PolicyStore,
        retriever: Any = None,
        explainer: Explainer | None = None,
        scorer: Any = None,
    ) -> None:
        # The allowlist. None of these tools can pay, deny or change a claim.
        self._tools = {
            "scan_for_injection": scan_for_injection,
            "get_policy": store.get_policy_view,
            "extract_amounts": extract_amounts,
        }
        self._retriever = retriever if retriever is not None else load_local_retriever()
        self._explainer = explainer if explainer is not None else Explainer()
        self._scorer = scorer if scorer is not None else default_scorer()
        self._graph = self._build_graph()

    @property
    def tool_names(self) -> list[str]:
        return sorted(self._tools)

    def call_tool(self, name: str, **kwargs):
        if name not in self._tools:
            raise UnknownToolError(f"Tool '{name}' is not on the allowlist")
        return self._tools[name](**kwargs)

    def _build_graph(self):
        graph = StateGraph(TriageState)
        for name, fn in [
            ("screen", self._screen),
            ("facts", self._facts),
            ("rules", self._rules),
            ("score", self._score),
            ("retrieve", self._retrieve),
            ("explain", self._explain),
            ("decide", self._decide),
        ]:
            graph.add_node(name, fn)
        graph.add_edge(START, "screen")
        graph.add_edge("screen", "facts")
        graph.add_edge("facts", "rules")
        graph.add_edge("rules", "score")
        # Only flagged claims need guidance from the knowledge base.
        graph.add_conditional_edges("score", self._needs_guidance, {"retrieve": "retrieve", "explain": "explain"})
        graph.add_edge("retrieve", "explain")
        graph.add_edge("explain", "decide")
        graph.add_edge("decide", END)
        return graph.compile()

    @staticmethod
    def _needs_guidance(state: TriageState) -> str:
        return "retrieve" if state["findings"] else "explain"

    def triage(self, claim: Claim) -> TriageResult:
        state = self._graph.invoke({"claim": claim, "audit": []})
        return TriageResult(
            claim_id=claim.claim_id,
            route=state["route"],
            findings=state["findings"],
            audit=state["audit"],
            explanation=state["explanation"],
            citations=state["citations"],
            retrieved_ids=tuple(d.metadata["id"] for d in state.get("guidelines", [])),
            anomaly_score=state["anomaly_score"],
        )

    def _screen(self, state: TriageState) -> dict:
        audit: list[dict] = []
        hits = self._call(audit, "scan_for_injection", texts=state["claim"].texts())
        return {"injection_hits": hits, "audit": audit}

    def _facts(self, state: TriageState) -> dict:
        claim, audit = state["claim"], []
        policy = self._call(audit, "get_policy", policy_id=claim.policy_id)
        amounts = self._call(audit, "extract_amounts", attachments=claim.attachments)
        return {"policy": policy, "amounts": amounts, "audit": audit}

    def _rules(self, state: TriageState) -> dict:
        route, findings = evaluate(
            state["claim"],
            Evidence(policy=state["policy"], injection_hits=state["injection_hits"], attachment_amounts=state["amounts"]),
        )
        return {"route": route, "findings": findings}

    def _score(self, state: TriageState) -> dict:
        policy = state["policy"]
        score = None if policy is None else self._scorer.score(state["claim"], policy)
        audit = [{"step": "score", "model": "isolation_forest", "advisory": True}]
        return {"anomaly_score": score, "audit": audit}

    def _retrieve(self, state: TriageState) -> dict:
        flags = [f.flag.value for f in state["findings"]]
        # The query uses only the loss type and rule flags, never claimant text.
        docs = self._retriever.invoke(build_query(state["claim"].loss_type, flags))
        audit = [{"step": "retrieve", "doc_ids": [d.metadata["id"] for d in docs]}]
        return {"guidelines": docs, "audit": audit}

    def _explain(self, state: TriageState) -> dict:
        flags = [f.flag.value for f in state["findings"]]
        text, citations, source = self._explainer.explain(state["route"], flags, state.get("guidelines", []))
        audit = [{"step": "explain", "source": source, "citations": list(citations)}]
        return {"explanation": text, "citations": citations, "audit": audit}

    def _decide(self, state: TriageState) -> dict:
        flags = [f.flag.value for f in state["findings"]]
        return {"audit": [{"step": "decide", "route": state["route"].value, "flags": flags}]}

    def _call(self, audit: list[dict], name: str, **kwargs):
        result = self.call_tool(name, **kwargs)
        # Audit records argument names and result size only, never claimant text.
        audit.append({"step": "tool", "tool": name, "args": sorted(kwargs), "result_type": type(result).__name__})
        return result
