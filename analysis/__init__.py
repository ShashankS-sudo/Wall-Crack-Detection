"""Classical DIP analysis modules for potential crack development & temporal growth."""

from analysis.incipient_risk import (
    IncipientDamageResult,
    analyze_incipient_damage,
    compute_structure_tensor_coherence,
)
from analysis.propagation import (
    CoalescenceAlert,
    PropagationForecastResult,
    PropagationTrajectory,
    analyze_crack_propagation,
)
from analysis.temporal_growth import (
    TemporalGrowthResult,
    compare_temporal_inspections,
)

__all__ = [
    "IncipientDamageResult",
    "analyze_incipient_damage",
    "compute_structure_tensor_coherence",
    "CoalescenceAlert",
    "PropagationForecastResult",
    "PropagationTrajectory",
    "analyze_crack_propagation",
    "TemporalGrowthResult",
    "compare_temporal_inspections",
]
