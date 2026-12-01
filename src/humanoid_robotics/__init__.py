"""Humanoid task-contract and evidence utilities."""

from .custody import audit_custody
from .fleet import audit_fleet
from .links import audit_links
from .multisite import audit_multisite
from .operating_cycles import audit_operating_cycles
from .readiness import audit_readiness
from .reserve_margin import audit_reserve_margin
from .robot_operations import audit_robot_operations
from .settlement import (
    allocate_robot_labor,
    build_settlement_contribution,
    canonical_json_bytes,
    check_safe_output_path,
    write_canonical_json,
)
from .settlement_003 import (
    OPERATION_SKILL_MAPPING,
    build_settlement_operations_contribution,
)
from .settlement_multisite import (
    allocate_multisite_robot_labor,
    build_fleet_spares_ledger,
    build_settlement_multisite_contribution,
)
from .storm_receipt import audit_storm_receipt
from .sweep import audit_sweep
from .task import TaskContractError, audit_task
from .variants import audit_variants

__all__ = [
    "OPERATION_SKILL_MAPPING",
    "TaskContractError",
    "allocate_multisite_robot_labor",
    "allocate_robot_labor",
    "audit_custody",
    "audit_fleet",
    "audit_links",
    "audit_multisite",
    "audit_operating_cycles",
    "audit_readiness",
    "audit_reserve_margin",
    "audit_robot_operations",
    "audit_storm_receipt",
    "audit_sweep",
    "audit_task",
    "audit_variants",
    "build_fleet_spares_ledger",
    "build_settlement_contribution",
    "build_settlement_multisite_contribution",
    "build_settlement_operations_contribution",
    "canonical_json_bytes",
    "check_safe_output_path",
    "write_canonical_json",
]
__version__ = "0.1.0"
