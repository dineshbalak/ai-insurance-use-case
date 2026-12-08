"""Advisory anomaly score for handler queue ordering. It never changes the route.

An IsolationForest is trained on synthetic claims from a seeded generator, so the eval set is not used
for training. In production it would be trained on historical claims, with handler outcomes as labels.
"""

from __future__ import annotations

import functools

import numpy as np
from sklearn.ensemble import IsolationForest

from .models import Claim, PolicyView


def claim_features(claim: Claim, policy: PolicyView) -> list[float]:
    return [
        claim.estimated_amount / policy.sum_insured,
        float((claim.report_date - claim.loss_date).days),
        float(policy.claims_last_3y),
    ]


def synthetic_training_matrix(n: int = 2000, seed: int = 7) -> np.ndarray:
    rng = np.random.default_rng(seed)
    amount_ratio = rng.lognormal(mean=np.log(0.08), sigma=0.6, size=n)
    days_to_report = rng.exponential(scale=3.0, size=n).round()
    claims_last_3y = rng.poisson(lam=0.4, size=n)
    return np.column_stack([amount_ratio, days_to_report, claims_last_3y])


class AnomalyScorer:
    def __init__(self, model: IsolationForest) -> None:
        self._model = model

    def score(self, claim: Claim, policy: PolicyView) -> float:
        """Higher means more unusual compared with typical claims."""
        x = np.array([claim_features(claim, policy)])
        return float(-self._model.score_samples(x)[0])


@functools.lru_cache(maxsize=1)
def default_scorer(seed: int = 7) -> AnomalyScorer:
    model = IsolationForest(n_estimators=200, random_state=seed)
    model.fit(synthetic_training_matrix(seed=seed))
    return AnomalyScorer(model)
