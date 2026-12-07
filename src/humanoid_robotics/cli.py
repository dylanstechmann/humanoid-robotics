"""Command-line entry point for humanoid task and interface audits."""

import argparse
import json
from pathlib import Path

from .anthro_specs import audit_anthro_specs
from .custody import audit_custody
from .fleet import audit_fleet
from .links import audit_links
from .multisite import audit_multisite
from .operating_cycles import audit_operating_cycles
from .readiness import audit_readiness
from .reserve_margin import SHARED_BUS_PROFILE_ARTIFACT, audit_reserve_margin
from .robot_operations import audit_robot_operations
from .settlement_intake import audit_settlement_run
from .storm_receipt import audit_storm_receipt
from .strict_json import load_strict
from .subsystem_evidence import audit_subsystem_evidence
from .sweep import audit_sweep
from .task import TaskContractError, audit_task
from .variants import audit_variants


def _read(path):
    document, _ = load_strict(path, str(path), TaskContractError)
    return document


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

    sweep = commands.add_parser("audit-sweep", help="audit a symbolic inert-transfer sweep report against pinned CAD fixtures")
    sweep.add_argument("contract", type=Path)
    sweep.add_argument("--workspace", type=Path, required=True)

    fleet = commands.add_parser("audit-fleet", help="audit aggregate synthetic fleet coverage against the pinned survey fixtures")
    fleet.add_argument("manifest", type=Path)
    fleet.add_argument("--workspace", type=Path, required=True)

    reserve = commands.add_parser("audit-reserve-margin", help="audit a synthetic habitat reserve-margin export as descriptive bookkeeping")
    reserve.add_argument("document", type=Path)
    reserve.add_argument("--workspace", type=Path, required=True)
    reserve.add_argument("--shared-bus-profile", default=SHARED_BUS_PROFILE_ARTIFACT,
                         help="shared-bus profile path relative to habitat-resource-sandbox")

    storm = commands.add_parser("audit-storm-receipt", help="audit a synthetic farm storm-sequence receipt as bounded bookkeeping")
    storm.add_argument("receipt", type=Path)
    storm.add_argument("sequence", type=Path)
    storm.add_argument("manifest", type=Path)

    operating = commands.add_parser("audit-operating-cycles", help="audit a reviewed OCE-CTL-01 operating-cycles export as bounded bookkeeping")
    operating.add_argument("cycles", type=Path)
    operating.add_argument("manifest", type=Path)
    operating.add_argument("--work-breakdown", type=Path, default=None,
                           help="optional BUNKER-01 work-breakdown register used to resolve declared workPackageId linkage")

    robot_operations = commands.add_parser("audit-robot-operations", help="audit the cross-portfolio robot-operations task registry")
    robot_operations.add_argument("registry", type=Path)
    robot_operations.add_argument("--workspace", type=Path, required=True)

    anthro_specs = commands.add_parser("audit-anthro-specs", help="audit Anthro-01 profile, covering specs, and fleet archetypes")
    anthro_specs.add_argument("profile", type=Path)

    settlement_run = commands.add_parser("audit-settlement-run", help="audit settlement-sim/contribution/1 intake bundles")
    settlement_run.add_argument("target", type=Path)
    settlement_run.add_argument("--allow-empty-dir", action="store_true")

    subsystem_evidence = commands.add_parser(
        "audit-subsystem-evidence",
        help="audit Stage 2 subsystem bench and protective-function evidence ledgers",
    )
    subsystem_evidence.add_argument("ledgers", type=Path, nargs="+")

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
        elif args.command == "audit-sweep":
            result = audit_sweep(_read(args.contract), args.workspace)
        elif args.command == "audit-fleet":
            result = audit_fleet(_read(args.manifest), args.workspace)
        elif args.command == "audit-reserve-margin":
            result = audit_reserve_margin(
                _read(args.document), args.workspace, profile_artifact=args.shared_bus_profile
            )
        elif args.command == "audit-storm-receipt":
            result = audit_storm_receipt(args.receipt, args.sequence, args.manifest)
        elif args.command == "audit-operating-cycles":
            result = audit_operating_cycles(args.cycles, args.manifest, args.work_breakdown)
        elif args.command == "audit-robot-operations":
            result = audit_robot_operations(_read(args.registry), args.workspace)
        elif args.command == "audit-anthro-specs":
            result = audit_anthro_specs(args.profile)
        elif args.command == "audit-settlement-run":
            result = audit_settlement_run(args.target, allow_empty_dir=args.allow_empty_dir)
        elif args.command == "audit-subsystem-evidence":
            result = audit_subsystem_evidence(args.ledgers)
        else:
            raise TaskContractError(f"unknown command: {args.command}")
    except TaskContractError as error:
        parser.exit(2, f"humanoid robotics audit failed: {error}\n")

    print(json.dumps(result, indent=2, allow_nan=False))
    if args.command in ("audit-task", "audit-variants", "audit-multisite", "audit-readiness",
                        "audit-custody", "audit-sweep", "audit-fleet", "audit-reserve-margin",
                        "audit-storm-receipt", "audit-operating-cycles", "audit-robot-operations"):
        if result["status"] in ("blocked", "deferred"):
            raise SystemExit(1)
    if args.command == "audit-links" and not result["active_inputs_compatible"]:
        raise SystemExit(1)
