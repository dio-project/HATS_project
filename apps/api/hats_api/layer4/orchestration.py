"""Persisted Layer 4 risk evaluation orchestration."""
from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime

from hats_api.layer3.contracts import Layer3OrderProposal
from hats_api.layer4.intraday_close import IntradayClosePolicy
from hats_api.layer4.persistence import Layer4RiskStore
from hats_api.layer4.risk import (
    Layer4AccountSnapshot,
    Layer4MarketSnapshot,
    Layer4RiskDecision,
    Layer4RiskPolicy,
    evaluate_layer4_risk,
)


@dataclass(frozen=True, slots=True)
class Layer4RiskEvaluationResult:
    decision: Layer4RiskDecision
    persistence_status: str


class Layer4RiskService:
    """Evaluate and persist every risk decision before OMS can initialize."""

    def __init__(
        self,
        *,
        policy: Layer4RiskPolicy,
        store: Layer4RiskStore,
        close_policy: IntradayClosePolicy | None = None,
    ) -> None:
        if not isinstance(policy, Layer4RiskPolicy):
            raise TypeError("policy must be a Layer4RiskPolicy")
        if not isinstance(store, Layer4RiskStore):
            raise TypeError("store must be a Layer4RiskStore")
        if close_policy is not None and not isinstance(close_policy, IntradayClosePolicy):
            raise TypeError("close_policy must be an IntradayClosePolicy")
        self.policy = policy
        self.store = store
        self.close_policy = (
            close_policy if close_policy is not None else IntradayClosePolicy()
        )

    def evaluate(
        self,
        proposal: Layer3OrderProposal,
        *,
        account: Layer4AccountSnapshot,
        market: Layer4MarketSnapshot,
        now_utc: datetime,
    ) -> Layer4RiskEvaluationResult:
        decision = evaluate_layer4_risk(
            proposal,
            account=account,
            market=market,
            policy=self.policy,
            now_utc=now_utc,
            close_policy=self.close_policy,
        )
        persistence_status = self.store.persist(decision)
        return Layer4RiskEvaluationResult(
            decision=decision,
            persistence_status=persistence_status,
        )
