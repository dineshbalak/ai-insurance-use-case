"""Claims triage proof of concept: an agentic routing assistant for motor first-notice-of-loss.

The agent gathers evidence with allowlisted read-only tools and routes each claim.
It never pays or denies. Synthetic data only.
"""

from .agent import TriageAgent
from .models import Claim, Route, TriageResult

__all__ = ["TriageAgent", "Claim", "Route", "TriageResult"]
