"""Command-line entry point for humanoid task and interface audits."""

import argparse
import json
from pathlib import Path

from .cap_inc_impact import build_cap_inc_simulation_impact
from .cap_inc_impact_v2 import build_targeted_fleet_relief_and_orbital_closure
from .capability_roadmap import build_capability_roadmap
from .custody import audit_custody
from .fleet import audit_fleet
from .links import audit_links
from .multisite import audit_multisite
from .operating_cycles import audit_operating_cycles
from .readiness import audit_readiness
from .reserve_margin import SHARED_BUS_PROFILE_ARTIFACT, audit_reserve_margin
from .robot_operations import audit_robot_operations
from .settlement import (
    DEFAULT_REPO_ROOT,
    allocate_robot_labor,
    build_settlement_contribution,
    canonical_json_bytes,
    check_safe_output_path,
    write_canonical_json,
)
from .settlement_003 import build_settlement_operations_contribution
from .settlement_004 import (
    build_fleet_relief_analysis,
    build_settlement_004_contribution,
)
from .settlement_005 import build_settlement_005_contribution
from .settlement_006 import build_settlement_006_contribution
from .settlement_006_audit import build_settlement_006_audit
from .settlement_007 import build_settlement_007_contribution
from .settlement_multisite import (
    build_fleet_spares_ledger,
    build_settlement_multisite_contribution,
)
from .stage0_stage1_envelope_spec import build_stage0_stage1_envelope_spec
from .storm_receipt import audit_storm_receipt
from .sweep import audit_sweep
from .task import TaskContractError, audit_task
from .variants import audit_variants

CANONICAL_EMIT_COMMANDS = (
    "emit-settlement",
    "allocate-robot-labor",
    "emit-settlement-002",
    "fleet-spares-ledger",
    "emit-settlement-003",
    "emit-capability-roadmap",
    "emit-fleet-relief",
    "emit-settlement-004",
    "emit-cap-inc-impact",
    "emit-settlement-005",
    "emit-targeted-fleet-relief",
    "emit-settlement-006",
    "emit-settlement-006-audit",
    "emit-settlement-007",
    "emit-stage0-stage1-spec",
)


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

    emit_settlement = commands.add_parser(
        "emit-settlement",
        help="emit a deterministic settlement-contribution/1 JSON from checked-in fixtures",
    )
    emit_settlement.add_argument("--repo-root", type=Path, default=DEFAULT_REPO_ROOT)
    emit_settlement.add_argument("--scenario", type=Path, default=None)
    emit_settlement.add_argument("--registry", type=Path, default=None)
    emit_settlement.add_argument("--operating-cycles", type=Path, default=None)
    emit_settlement.add_argument("--sweep-report", type=Path, default=None)
    emit_settlement.add_argument("--site", default=None)
    emit_settlement.add_argument("--out", type=Path, default=None)
    emit_settlement.add_argument("--force", action="store_true")

    alloc_labor = commands.add_parser(
        "allocate-robot-labor",
        help="compute deterministic per-zone robot_labor allocation across requesting settlement zones",
    )
    alloc_labor.add_argument("--repo-root", type=Path, default=DEFAULT_REPO_ROOT)
    alloc_labor.add_argument("--scenario", type=Path, default=None)
    alloc_labor.add_argument("--registry", type=Path, default=None)
    alloc_labor.add_argument("--operating-cycles", type=Path, default=None)
    alloc_labor.add_argument("--sweep-report", type=Path, default=None)
    alloc_labor.add_argument("--requests", type=Path, default=None)
    alloc_labor.add_argument("--out", type=Path, default=None)
    alloc_labor.add_argument("--force", action="store_true")

    emit_s2 = commands.add_parser(
        "emit-settlement-002",
        help="emit a deterministic 7-site settlement-contribution/2 JSON from checked-in fixtures",
    )
    emit_s2.add_argument("--repo-root", type=Path, default=DEFAULT_REPO_ROOT)
    emit_s2.add_argument("--scenario", type=Path, default=None)
    emit_s2.add_argument("--registry", type=Path, default=None)
    emit_s2.add_argument("--operating-cycles", type=Path, default=None)
    emit_s2.add_argument("--sweep-report", type=Path, default=None)
    emit_s2.add_argument("--out", type=Path, default=None)
    emit_s2.add_argument("--force", action="store_true")

    spares_ledger = commands.add_parser(
        "fleet-spares-ledger",
        help="compute the 7-site robot fleet operations and fabrication-spares request ledger",
    )
    spares_ledger.add_argument("--repo-root", type=Path, default=DEFAULT_REPO_ROOT)
    spares_ledger.add_argument("--scenario", type=Path, default=None)
    spares_ledger.add_argument("--registry", type=Path, default=None)
    spares_ledger.add_argument("--operating-cycles", type=Path, default=None)
    spares_ledger.add_argument("--sweep-report", type=Path, default=None)
    spares_ledger.add_argument("--out", type=Path, default=None)
    spares_ledger.add_argument("--force", action="store_true")

    emit_s3 = commands.add_parser(
        "emit-settlement-003",
        help="emit a deterministic 9-site operations-contribution/1 JSON for settlement-003",
    )
    emit_s3.add_argument("--repo-root", type=Path, default=DEFAULT_REPO_ROOT)
    emit_s3.add_argument("--scenario", type=Path, default=None)
    emit_s3.add_argument("--registry", type=Path, default=None)
    emit_s3.add_argument("--profile", type=Path, default=None)
    emit_s3.add_argument("--settlement-002-contribution", type=Path, default=None)
    emit_s3.add_argument("--spares-requests", type=Path, default=None)
    emit_s3.add_argument("--out", type=Path, default=None)
    emit_s3.add_argument("--force", action="store_true")

    emit_roadmap = commands.add_parser(
        "emit-capability-roadmap",
        help="emit a deterministic humanoid-capability-roadmap/1 JSON from Phase 3 allocation gaps",
    )
    emit_roadmap.add_argument("--repo-root", type=Path, default=DEFAULT_REPO_ROOT)
    emit_roadmap.add_argument("--gaps-csv", type=Path, default=None)
    emit_roadmap.add_argument("--site-summary-csv", type=Path, default=None)
    emit_roadmap.add_argument("--scenario", type=Path, default=None)
    emit_roadmap.add_argument("--contribution", type=Path, default=None)
    emit_roadmap.add_argument("--spares-requests", type=Path, default=None)
    emit_roadmap.add_argument("--profile", type=Path, default=None)
    emit_roadmap.add_argument("--out", type=Path, default=None)
    emit_roadmap.add_argument("--force", action="store_true")

    emit_relief = commands.add_parser(
        "emit-fleet-relief",
        help="emit a deterministic humanoid-fleet-relief-analysis/1 JSON for settlement-004",
    )
    emit_relief.add_argument("--repo-root", type=Path, default=DEFAULT_REPO_ROOT)
    emit_relief.add_argument("--scenario", type=Path, default=None)
    emit_relief.add_argument("--site-summary-csv", type=Path, default=None)
    emit_relief.add_argument("--capability-roadmap", type=Path, default=None)
    emit_relief.add_argument("--registry", type=Path, default=None)
    emit_relief.add_argument("--profile", type=Path, default=None)
    emit_relief.add_argument("--settlement-002-contribution", type=Path, default=None)
    emit_relief.add_argument("--spares-requests", type=Path, default=None)
    emit_relief.add_argument("--out", type=Path, default=None)
    emit_relief.add_argument("--force", action="store_true")

    emit_s4 = commands.add_parser(
        "emit-settlement-004",
        help="emit a deterministic 9-site operations-contribution/2 JSON for settlement-004",
    )
    emit_s4.add_argument("--repo-root", type=Path, default=DEFAULT_REPO_ROOT)
    emit_s4.add_argument("--scenario", type=Path, default=None)
    emit_s4.add_argument("--registry", type=Path, default=None)
    emit_s4.add_argument("--profile", type=Path, default=None)
    emit_s4.add_argument("--settlement-002-contribution", type=Path, default=None)
    emit_s4.add_argument("--spares-requests", type=Path, default=None)
    emit_s4.add_argument("--fleet-relief", type=Path, default=None)
    emit_s4.add_argument("--out", type=Path, default=None)
    emit_s4.add_argument("--force", action="store_true")

    emit_impact = commands.add_parser(
        "emit-cap-inc-impact",
        help="emit a deterministic humanoid-cap-inc-simulation-impact/1 JSON from Phase 3 counterfactual CSVs",
    )
    emit_impact.add_argument("--repo-root", type=Path, default=DEFAULT_REPO_ROOT)
    emit_impact.add_argument("--counterfactual-csv", type=Path, default=None)
    emit_impact.add_argument("--gaps-csv", type=Path, default=None)
    emit_impact.add_argument("--site-summary-csv", type=Path, default=None)
    emit_impact.add_argument("--scenario", type=Path, default=None)
    emit_impact.add_argument("--capability-roadmap", type=Path, default=None)
    emit_impact.add_argument("--fleet-relief", type=Path, default=None)
    emit_impact.add_argument("--contribution", type=Path, default=None)
    emit_impact.add_argument("--profile", type=Path, default=None)
    emit_impact.add_argument("--out", type=Path, default=None)
    emit_impact.add_argument("--force", action="store_true")

    emit_s5 = commands.add_parser(
        "emit-settlement-005",
        help="emit a deterministic 9-site operations-contribution/3 JSON for settlement-005",
    )
    emit_s5.add_argument("--repo-root", type=Path, default=DEFAULT_REPO_ROOT)
    emit_s5.add_argument("--scenario", type=Path, default=None)
    emit_s5.add_argument("--registry", type=Path, default=None)
    emit_s5.add_argument("--profile", type=Path, default=None)
    emit_s5.add_argument("--settlement-002-contribution", type=Path, default=None)
    emit_s5.add_argument("--spares-requests", type=Path, default=None)
    emit_s5.add_argument("--fleet-relief", type=Path, default=None)
    emit_s5.add_argument("--out", type=Path, default=None)
    emit_s5.add_argument("--force", action="store_true")

    emit_targeted = commands.add_parser(
        "emit-targeted-fleet-relief",
        help="emit a deterministic settlement-005 targeted fleet-relief & orbital closure JSON",
    )
    emit_targeted.add_argument("--repo-root", type=Path, default=DEFAULT_REPO_ROOT)
    emit_targeted.add_argument("--counterfactual-csv", type=Path, default=None)
    emit_targeted.add_argument("--energy-thermal-csv", type=Path, default=None)
    emit_targeted.add_argument("--site-summary-csv", type=Path, default=None)
    emit_targeted.add_argument("--skill-gaps-csv", type=Path, default=None)
    emit_targeted.add_argument("--scenario", type=Path, default=None)
    emit_targeted.add_argument("--contribution", type=Path, default=None)
    emit_targeted.add_argument("--settlement-004-impact", type=Path, default=None)
    emit_targeted.add_argument("--fleet-relief", type=Path, default=None)
    emit_targeted.add_argument("--capability-roadmap", type=Path, default=None)
    emit_targeted.add_argument("--spares-requests", type=Path, default=None)
    emit_targeted.add_argument("--profile", type=Path, default=None)
    emit_targeted.add_argument("--out", type=Path, default=None)
    emit_targeted.add_argument("--force", action="store_true")

    emit_s6 = commands.add_parser(
        "emit-settlement-006",
        help="emit a deterministic 9-site operations-contribution/4 JSON for settlement-006",
    )
    emit_s6.add_argument("--repo-root", type=Path, default=DEFAULT_REPO_ROOT)
    emit_s6.add_argument("--scenario", type=Path, default=None)
    emit_s6.add_argument("--registry", type=Path, default=None)
    emit_s6.add_argument("--profile", type=Path, default=None)
    emit_s6.add_argument("--settlement-002-contribution", type=Path, default=None)
    emit_s6.add_argument("--spares-requests", type=Path, default=None)
    emit_s6.add_argument("--fleet-relief", type=Path, default=None)
    emit_s6.add_argument("--out", type=Path, default=None)
    emit_s6.add_argument("--force", action="store_true")

    emit_s6_audit = commands.add_parser(
        "emit-settlement-006-audit",
        help="emit a deterministic settlement-006 matched-payback, burst-thermal & CAP-INC R0 readiness audit JSON",
    )
    emit_s6_audit.add_argument("--repo-root", type=Path, default=DEFAULT_REPO_ROOT)
    emit_s6_audit.add_argument("--site-summary-csv", type=Path, default=None)
    emit_s6_audit.add_argument("--counterfactual-csv", type=Path, default=None)
    emit_s6_audit.add_argument("--energy-thermal-csv", type=Path, default=None)
    emit_s6_audit.add_argument("--closure-trade-csv", type=Path, default=None)
    emit_s6_audit.add_argument("--scenario", type=Path, default=None)
    emit_s6_audit.add_argument("--contribution", type=Path, default=None)
    emit_s6_audit.add_argument("--capability-roadmap", type=Path, default=None)
    emit_s6_audit.add_argument("--fleet-relief", type=Path, default=None)
    emit_s6_audit.add_argument("--profile", type=Path, default=None)
    emit_s6_audit.add_argument("--out", type=Path, default=None)
    emit_s6_audit.add_argument("--force", action="store_true")

    emit_s7 = commands.add_parser(
        "emit-settlement-007",
        help="emit a deterministic 9-site operations-contribution/5 JSON for settlement-007",
    )
    emit_s7.add_argument("--repo-root", type=Path, default=DEFAULT_REPO_ROOT)
    emit_s7.add_argument("--scenario", type=Path, default=None)
    emit_s7.add_argument("--registry", type=Path, default=None)
    emit_s7.add_argument("--profile", type=Path, default=None)
    emit_s7.add_argument("--settlement-002-contribution", type=Path, default=None)
    emit_s7.add_argument("--spares-requests", type=Path, default=None)
    emit_s7.add_argument("--fleet-relief", type=Path, default=None)
    emit_s7.add_argument("--out", type=Path, default=None)
    emit_s7.add_argument("--force", action="store_true")

    emit_s7_spec = commands.add_parser(
        "emit-stage0-stage1-spec",
        help="emit a deterministic settlement-007 CAP-INC Stage-0->Stage-1 GD&T, R0 kinematic envelope & metrology JSON",
    )
    emit_s7_spec.add_argument("--repo-root", type=Path, default=DEFAULT_REPO_ROOT)
    emit_s7_spec.add_argument("--counterfactual-csv", type=Path, default=None)
    emit_s7_spec.add_argument("--skill-gaps-csv", type=Path, default=None)
    emit_s7_spec.add_argument("--scenario", type=Path, default=None)
    emit_s7_spec.add_argument("--contribution", type=Path, default=None)
    emit_s7_spec.add_argument("--capability-roadmap", type=Path, default=None)
    emit_s7_spec.add_argument("--settlement-006-audit", type=Path, default=None)
    emit_s7_spec.add_argument("--profile", type=Path, default=None)
    emit_s7_spec.add_argument("--readiness-check", type=Path, default=None)
    emit_s7_spec.add_argument("--sweep-report", type=Path, default=None)
    emit_s7_spec.add_argument("--out", type=Path, default=None)
    emit_s7_spec.add_argument("--force", action="store_true")

    args = parser.parse_args(argv)
    try:
        if args.command in CANONICAL_EMIT_COMMANDS and args.out is not None:
            check_safe_output_path(args.out, force=args.force)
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
        elif args.command == "emit-settlement":
            result = build_settlement_contribution(
                repo_root=args.repo_root,
                scenario_path=args.scenario,
                registry_path=args.registry,
                operating_cycles_path=args.operating_cycles,
                sweep_report_path=args.sweep_report,
                site=args.site,
            )
        elif args.command == "allocate-robot-labor":
            result = allocate_robot_labor(
                repo_root=args.repo_root,
                scenario_path=args.scenario,
                registry_path=args.registry,
                operating_cycles_path=args.operating_cycles,
                sweep_report_path=args.sweep_report,
                requests_path=args.requests,
            )
        elif args.command == "emit-settlement-002":
            result = build_settlement_multisite_contribution(
                repo_root=args.repo_root,
                scenario_path=args.scenario,
                registry_path=args.registry,
                operating_cycles_path=args.operating_cycles,
                sweep_report_path=args.sweep_report,
            )
        elif args.command == "fleet-spares-ledger":
            result = build_fleet_spares_ledger(
                repo_root=args.repo_root,
                scenario_path=args.scenario,
                registry_path=args.registry,
                operating_cycles_path=args.operating_cycles,
                sweep_report_path=args.sweep_report,
            )
        elif args.command == "emit-settlement-003":
            result = build_settlement_operations_contribution(
                repo_root=args.repo_root,
                scenario_path=args.scenario,
                registry_path=args.registry,
                profile_path=args.profile,
                contribution_v2_path=args.settlement_002_contribution,
                spares_requests_path=args.spares_requests,
            )
        elif args.command == "emit-capability-roadmap":
            result = build_capability_roadmap(
                repo_root=args.repo_root,
                gaps_csv_path=args.gaps_csv,
                site_summary_csv_path=args.site_summary_csv,
                scenario_path=args.scenario,
                contribution_path=args.contribution,
                spares_requests_path=args.spares_requests,
                profile_path=args.profile,
            )
        elif args.command == "emit-fleet-relief":
            result = build_fleet_relief_analysis(
                repo_root=args.repo_root,
                scenario_path=args.scenario,
                site_summary_csv_path=args.site_summary_csv,
                capability_roadmap_path=args.capability_roadmap,
                registry_path=args.registry,
                profile_path=args.profile,
                contribution_v2_path=args.settlement_002_contribution,
                spares_requests_path=args.spares_requests,
            )
        elif args.command == "emit-settlement-004":
            result = build_settlement_004_contribution(
                repo_root=args.repo_root,
                scenario_path=args.scenario,
                registry_path=args.registry,
                profile_path=args.profile,
                contribution_v2_path=args.settlement_002_contribution,
                spares_requests_path=args.spares_requests,
                fleet_relief_path=args.fleet_relief,
            )
        elif args.command == "emit-cap-inc-impact":
            result = build_cap_inc_simulation_impact(
                repo_root=args.repo_root,
                counterfactual_csv_path=args.counterfactual_csv,
                gaps_csv_path=args.gaps_csv,
                site_summary_csv_path=args.site_summary_csv,
                scenario_path=args.scenario,
                capability_roadmap_path=args.capability_roadmap,
                fleet_relief_path=args.fleet_relief,
                contribution_path=args.contribution,
                profile_path=args.profile,
            )
        elif args.command == "emit-settlement-005":
            result = build_settlement_005_contribution(
                repo_root=args.repo_root,
                scenario_path=args.scenario,
                registry_path=args.registry,
                profile_path=args.profile,
                contribution_v2_path=args.settlement_002_contribution,
                spares_requests_path=args.spares_requests,
                fleet_relief_path=args.fleet_relief,
            )
        elif args.command == "emit-targeted-fleet-relief":
            result = build_targeted_fleet_relief_and_orbital_closure(
                repo_root=args.repo_root,
                counterfactual_csv_path=args.counterfactual_csv,
                energy_thermal_csv_path=args.energy_thermal_csv,
                site_summary_csv_path=args.site_summary_csv,
                skill_gaps_csv_path=args.skill_gaps_csv,
                scenario_path=args.scenario,
                contribution_path=args.contribution,
                settlement_004_impact_path=args.settlement_004_impact,
                fleet_relief_path=args.fleet_relief,
                capability_roadmap_path=args.capability_roadmap,
                spares_requests_path=args.spares_requests,
                profile_path=args.profile,
            )
        elif args.command == "emit-settlement-006":
            result = build_settlement_006_contribution(
                repo_root=args.repo_root,
                scenario_path=args.scenario,
                registry_path=args.registry,
                profile_path=args.profile,
                contribution_v2_path=args.settlement_002_contribution,
                spares_requests_path=args.spares_requests,
                fleet_relief_path=args.fleet_relief,
            )
        elif args.command == "emit-settlement-006-audit":
            result = build_settlement_006_audit(
                repo_root=args.repo_root,
                site_summary_csv_path=args.site_summary_csv,
                counterfactual_csv_path=args.counterfactual_csv,
                energy_thermal_csv_path=args.energy_thermal_csv,
                closure_trade_csv_path=args.closure_trade_csv,
                scenario_path=args.scenario,
                contribution_path=args.contribution,
                capability_roadmap_path=args.capability_roadmap,
                fleet_relief_path=args.fleet_relief,
                profile_path=args.profile,
            )
        elif args.command == "emit-settlement-007":
            result = build_settlement_007_contribution(
                repo_root=args.repo_root,
                scenario_path=args.scenario,
                registry_path=args.registry,
                profile_path=args.profile,
                contribution_v2_path=args.settlement_002_contribution,
                spares_requests_path=args.spares_requests,
                fleet_relief_path=args.fleet_relief,
            )
        elif args.command == "emit-stage0-stage1-spec":
            result = build_stage0_stage1_envelope_spec(
                repo_root=args.repo_root,
                counterfactual_csv_path=args.counterfactual_csv,
                skill_gaps_csv_path=args.skill_gaps_csv,
                scenario_path=args.scenario,
                contribution_path=args.contribution,
                capability_roadmap_path=args.capability_roadmap,
                settlement_006_audit_path=args.settlement_006_audit,
                profile_path=args.profile,
                readiness_check_path=args.readiness_check,
                sweep_report_path=args.sweep_report,
            )
        else:
            raise TaskContractError(f"unknown command: {args.command}")
        if args.command in CANONICAL_EMIT_COMMANDS and args.out is not None:
            payload, digest = write_canonical_json(result, args.out, force=args.force)
            receipt = {
                "schema": result["schema"],
                "status": "exported",
                "out": str(args.out),
                "bytes": len(payload),
                "sha256": digest,
            }
            print(canonical_json_bytes(receipt).decode("utf-8"), end="")
            return 0
    except TaskContractError as error:
        parser.exit(2, f"humanoid robotics audit failed: {error}\n")

    if args.command in CANONICAL_EMIT_COMMANDS:
        print(canonical_json_bytes(result).decode("utf-8"), end="")
        return 0

    print(json.dumps(result, indent=2, allow_nan=False))
    if args.command in ("audit-task", "audit-variants", "audit-multisite", "audit-readiness",
                        "audit-custody", "audit-sweep", "audit-fleet", "audit-reserve-margin",
                        "audit-storm-receipt", "audit-operating-cycles", "audit-robot-operations"):
        if result["status"] in ("blocked", "deferred"):
            raise SystemExit(1)
    if args.command == "audit-links" and not result["active_inputs_compatible"]:
        raise SystemExit(1)
