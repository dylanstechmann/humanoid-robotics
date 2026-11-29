"""Command-line entry point for humanoid task and interface audits."""

import argparse
import json
from pathlib import Path

from .custody import audit_custody
from .links import audit_links
from .multisite import audit_multisite
from .readiness import audit_readiness
from .task import TaskContractError, audit_task
from .variants import audit_variants


def _read(path):
    try:
        return json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as error:
        raise TaskContractError(f"cannot read {path}: {error}") from error


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)

    task = commands.add_parser("audit-task", help="audit a simulation task contract")
    task.add_argument("task", type=Path)
    task.add_argument("--workspace", type=Path, required=True)

    links = commands.add_parser("audit-links", help="audit cross-project artifact references")
    links.add_argument("manifest", type=Path)
    links.add_argument("--workspace", type=Path, required=True)

    variants = commands.add_parser("audit-variants", help="audit comparative manual, fixed-arm, and humanoid variants")
    variants.add_argument("contract", type=Path)
    variants.add_argument("--workspace", type=Path, required=True)

    multisite = commands.add_parser("audit-multisite", help="audit multi-site simulation rehearsal eligibility")
    multisite.add_argument("matrix", type=Path)
    multisite.add_argument("--workspace", type=Path, required=True)

    readiness = commands.add_parser("audit-readiness", help="audit Stage 0-4 fabrication and subsystem qualification gates")
    readiness.add_argument("manifest", type=Path)
    readiness.add_argument("--workspace", type=Path, required=True)

    custody = commands.add_parser("audit-custody", help="audit a research-side receipt strictly as an inert logistics record")
    custody.add_argument("receipt", type=Path)

    args = parser.parse_args(argv)
    try:
        if args.command == "audit-task":
            result = audit_task(_read(args.task), args.workspace)
        elif args.command == "audit-links":
            result = audit_links(_read(args.manifest), args.workspace)
        elif args.command == "audit-variants":
            result = audit_variants(_read(args.contract), args.workspace)
        elif args.command == "audit-multisite":
            result = audit_multisite(_read(args.matrix), args.workspace)
        elif args.command == "audit-readiness":
            result = audit_readiness(_read(args.manifest), args.workspace)
        elif args.command == "audit-custody":
            result = audit_custody(_read(args.receipt), source_path=args.receipt)
        else:
            raise TaskContractError(f"unknown command: {args.command}")
    except TaskContractError as error:
        parser.exit(2, f"humanoid robotics audit failed: {error}\n")

    print(json.dumps(result, indent=2, allow_nan=False))
    if args.command in ("audit-task", "audit-variants", "audit-multisite", "audit-readiness", "audit-custody"):
        if result["status"] == "blocked":
            raise SystemExit(1)
    if args.command == "audit-links" and not result["active_inputs_compatible"]:
        raise SystemExit(1)
