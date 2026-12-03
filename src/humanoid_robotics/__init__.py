"""Humanoid task-contract and evidence utilities."""

from .cap_inc_impact import (
    CAP_INC_IMPACT_SCHEMA,
    build_cap_inc_simulation_impact,
    validate_cap_inc_simulation_impact,
)
from .cap_inc_impact_v2 import (
    TARGETED_FLEET_RELIEF_SCHEMA,
    build_targeted_fleet_relief_and_orbital_closure,
    validate_targeted_fleet_relief_and_orbital_closure,
)
from .capability_roadmap import (
    CAPABILITY_INCREMENT_SPECS,
    ROADMAP_SCHEMA,
    build_capability_roadmap,
    validate_capability_roadmap,
)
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
from .settlement_004 import (
    FLEET_RELIEF_SCHEMA,
    build_fleet_relief_analysis,
    build_settlement_004_contribution,
    validate_fleet_relief_analysis,
)
from .settlement_005 import (
    SETTLEMENT_005_ACTIVE_DEPENDENCIES,
    build_settlement_005_contribution,
)
from .settlement_006 import (
    SETTLEMENT_006_ACTIVE_DEPENDENCIES,
    build_settlement_006_contribution,
)
from .settlement_006_audit import (
    SETTLEMENT_006_AUDIT_SCHEMA,
    build_settlement_006_audit,
    validate_settlement_006_audit,
)
from .settlement_007 import (
    SETTLEMENT_007_ACTIVE_DEPENDENCIES,
    build_settlement_007_contribution,
)
from .settlement_multisite import (
    allocate_multisite_robot_labor,
    build_fleet_spares_ledger,
    build_settlement_multisite_contribution,
)
from .stage0_stage1_envelope_spec import (
    STAGE0_STAGE1_ENVELOPE_SPEC_SCHEMA,
    build_stage0_stage1_envelope_spec,
    validate_stage0_stage1_envelope_spec,
)
from .storm_receipt import audit_storm_receipt
from .sweep import audit_sweep
from .task import TaskContractError, audit_task
from .variants import audit_variants

__all__ = [
    "CAPABILITY_INCREMENT_SPECS",
    "CAP_INC_IMPACT_SCHEMA",
    "FLEET_RELIEF_SCHEMA",
    "OPERATION_SKILL_MAPPING",
    "ROADMAP_SCHEMA",
    "SETTLEMENT_005_ACTIVE_DEPENDENCIES",
    "SETTLEMENT_006_ACTIVE_DEPENDENCIES",
    "SETTLEMENT_006_AUDIT_SCHEMA",
    "SETTLEMENT_007_ACTIVE_DEPENDENCIES",
    "STAGE0_STAGE1_ENVELOPE_SPEC_SCHEMA",
    "TARGETED_FLEET_RELIEF_SCHEMA",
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
    "build_cap_inc_simulation_impact",
    "build_capability_roadmap",
    "build_fleet_relief_analysis",
    "build_fleet_spares_ledger",
    "build_settlement_004_contribution",
    "build_settlement_005_contribution",
    "build_settlement_006_audit",
    "build_settlement_006_contribution",
    "build_settlement_007_contribution",
    "build_settlement_contribution",
    "build_settlement_multisite_contribution",
    "build_settlement_operations_contribution",
    "build_stage0_stage1_envelope_spec",
    "build_targeted_fleet_relief_and_orbital_closure",
    "canonical_json_bytes",
    "check_safe_output_path",
    "validate_cap_inc_simulation_impact",
    "validate_capability_roadmap",
    "validate_fleet_relief_analysis",
    "validate_settlement_006_audit",
    "validate_stage0_stage1_envelope_spec",
    "validate_targeted_fleet_relief_and_orbital_closure",
    "write_canonical_json",
]
__version__ = "0.1.0"
