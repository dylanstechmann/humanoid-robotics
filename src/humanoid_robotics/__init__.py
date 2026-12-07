"""Humanoid task-contract and evidence utilities."""

from .anthro_specs import audit_anthro_specs
from .custody import audit_custody
from .fleet import audit_fleet
from .links import audit_links
from .multisite import audit_multisite
from .operating_cycles import audit_operating_cycles
from .readiness import audit_readiness
from .reserve_margin import audit_reserve_margin
from .robot_operations import audit_robot_operations
from .settlement_intake import audit_settlement_run, validate_contribution_doc
from .storm_receipt import audit_storm_receipt
from .subsystem_evidence import audit_subsystem_evidence, validate_subsystem_evidence_doc
from .sweep import audit_sweep
from .task import TaskContractError, audit_task
from .variants import audit_variants

__all__ = [
    "TaskContractError",
    "audit_anthro_specs",
    "audit_custody",
    "audit_fleet",
    "audit_links",
    "audit_multisite",
    "audit_operating_cycles",
    "audit_readiness",
    "audit_reserve_margin",
    "audit_robot_operations",
    "audit_settlement_run",
    "audit_storm_receipt",
    "audit_subsystem_evidence",
    "audit_sweep",
    "audit_task",
    "audit_variants",
    "validate_contribution_doc",
    "validate_subsystem_evidence_doc",
]
__version__ = "0.1.0"
