"""V10.1 Locked Physics Controller entry point (re-exported from final_solution.physics)."""
from final_solution.physics import (
    LOCKED_V9_BASE_PARAMS,
    LOCKED_V10_OVERRIDES,
    LOCKED_V10_PARAMS,
    PhysicsOptimalPolicyV10,
)

__all__ = [
    "PhysicsOptimalPolicyV10",
    "LOCKED_V9_BASE_PARAMS",
    "LOCKED_V10_OVERRIDES",
    "LOCKED_V10_PARAMS",
]
