"""Humanoid task-contract and evidence utilities."""

from .custody import audit_custody
from .links import audit_links
from .multisite import audit_multisite
from .readiness import audit_readiness
from .task import TaskContractError, audit_task
from .variants import audit_variants

__all__ = [
    "TaskContractError",
    "audit_custody",
    "audit_links",
    "audit_multisite",
    "audit_readiness",
    "audit_task",
    "audit_variants",
]
__version__ = "0.1.0"
