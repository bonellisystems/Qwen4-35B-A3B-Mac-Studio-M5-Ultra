"""SearchEvo 4-Layer Evolvable Agent Harness for Frozen Qwen4-35B-A3B.

Layers (bottom-up evolution order L4 -> L3 -> L2 -> L1):
  - L4: RetrievalTools (budget-bounded file slices, symbol search, test-failure digests)
  - L3: EvidenceLedger / EvidenceMemory (append-only verified facts, test matrix, ruled-out hypotheses)
  - L2: LoopControl (thrash/oscillation detection + verify-before-exit gate)
  - L1: ResearchPlanner + EvolutionRunner (decomposition scaffold + locked-eval SIM ledger gate)
"""
from .searchevo_harness import (
    EvidenceLedger,
    EvidenceMemory,
    EvolutionDecision,
    EvolutionRunner,
    FactEntry,
    HarnessConfig,
    HypothesisEntry,
    LoopControl,
    ResearchPlanner,
    RetrievalTools,
    SearchEvoHarness,
    TestStatus,
    is_searchevo_requested,
)

__all__ = [
    "EvidenceLedger",
    "EvidenceMemory",
    "EvolutionDecision",
    "EvolutionRunner",
    "FactEntry",
    "HarnessConfig",
    "HypothesisEntry",
    "LoopControl",
    "ResearchPlanner",
    "RetrievalTools",
    "SearchEvoHarness",
    "TestStatus",
    "is_searchevo_requested",
]
