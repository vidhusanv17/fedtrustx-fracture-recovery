"""FedTrustX: trust-aware aggregation for federated fracture-recovery prediction."""

from .aggregation import (
    CoordinateMedian,
    FedAvg,
    FedTrustX,
    FedTrustXConfig,
    FLTrust,
    MultiKrum,
    RoundResult,
    TrimmedMean,
    build_rule,
)

__version__ = "0.1.0"

__all__ = [
    "CoordinateMedian",
    "FedAvg",
    "FedTrustX",
    "FedTrustXConfig",
    "FLTrust",
    "MultiKrum",
    "RoundResult",
    "TrimmedMean",
    "build_rule",
]
