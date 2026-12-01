"""Settlement-002 7-site contribution emitter and fabrication-spares request ledger.

AI-assisted personal hobby and learning prototype. Extends the checked-in
``humanoid-robotics`` robotics-bay capacity model across all 7 ``settlement-002``
comparative sites (``earth-subsurface``, ``moon-subsurface``, ``mars-subsurface``,
``earth-underwater``, ``orbital-station``, ``satellite-platform``, ``sky-island``;
integrated ``deep-space-ship`` remains explicitly deferred), allocates per-site
robot labor across settlement zones, and computes a deterministic recurring
wear-part fabrication request ledger (``humanoid-robotics/fabrication-spares-ledger/1``)
directed to ``open-construction-equipment`` (``fabrication-yard``).

Unmodeled physical resources (including ``consumables_kg_per_day``) remain
``not_assessed`` and are never imputed. ``BG-001..015`` remain UNRESOLVED,
``sustainability`` remains ``not_assessed``, and ``simulation_only=true``,
``physical_operation_authorized=false``, ``fabrication_release=false``,
``eligible_for_fabrication=false``, ``manufacturing_release=false``, and
``human_review_required=true`` hold everywhere.
"""

from __future__ import annotations

from decimal import Decimal
from pathlib import Path
from typing import Any

from .operating_cycles import CANONICAL_GATE_IDS
from .settlement import (
    CANONICAL_REQUESTING_ZONES,
    DEFAULT_OPERATING_CYCLES_RELPATH,
    DEFAULT_REGISTRY_RELPATH,
    DEFAULT_REPO_ROOT,
    DEFAULT_SWEEP_REPORT_RELPATH,
    REPO_NAME,
    ZERO,
    ZONE_ID,
    ZONE_TO_DOMAIN,
    _check_no_forbidden_flags,
    _dec,
    _extract_capacity,
    _fmt_dec,
    _load_json_object,
    _q6,
    _to_float,
    _validate_zone_requests,
    canonical_json_bytes,
    check_safe_output_path,
    sha256_bytes,
    write_canonical_json,
)
from .task import TaskContractError, _list, _object, _text

SCENARIO_V2_SCHEMA = "settlement-scenario/2"
CONTRIBUTION_V2_SCHEMA = "settlement-contribution/2"
SPARES_LEDGER_SCHEMA = "humanoid-robotics/fabrication-spares-ledger/1"
MULTISITE_ALLOCATION_SCHEMA = "humanoid-robotics/multisite-robot-labor-allocation/1"

EXPECTED_SCENARIO_V2_ID = "settlement-002"
PINNED_SCENARIO_V2_SHA256 = (
    "6ea84242c01b3dfdb44ce62723e6de99651c0ccab531f7f120cfd0ea1b35e9ea"
)
PINNED_SCENARIO_V2_BYTES = 9129

DEFAULT_SCENARIO_V2_RELPATH = "examples/settlement-002/scenario.json"
DEFAULT_CONTRIBUTION_V2_RELPATH = "examples/settlement-002/contribution.json"
DEFAULT_SPARES_LEDGER_RELPATH = "examples/settlement-002/spares-requests.json"

DEFAULT_GENERATED_BY_V2 = (
    "PYTHONPATH=src python3 -B -m humanoid_robotics emit-settlement-002 "
    "--out examples/settlement-002/contribution.json"
)
DEFAULT_GENERATED_BY_SPARES = (
    "PYTHONPATH=src python3 -B -m humanoid_robotics fleet-spares-ledger "
    "--out examples/settlement-002/spares-requests.json"
)

VALID_SITE_TIERS = frozenset({"priority_integrated", "comparative_exploration"})
VALID_APPLICABILITIES = frozenset({"applicable", "limited_envelope", "not_applicable"})

TARGET_SPARES_REPO = "open-construction-equipment"
TARGET_SPARES_ZONE = "fabrication-yard"
TARGET_SPARES_SERVICE = "fabrication_bay_time"

SEVEN = Decimal("7")
HUNDRED = Decimal("100")
ONE = Decimal("1")

# Anchored/tethered microgravity subsets mapped directly to registered Pocket Pal
# operation IDs in examples/robot-operations-registry.json (0.5 h and 1.0 kWh each).
ORBITAL_STATION_POCKET_PAL_OPS = (
    "habitat-scrubber-spares-restock",
    "habitat-treatment-spares-restock",
    "habitat-rejection-spares-restock",
    "lab-bioprinting-inert-custody-receipt",
    "lab-artificial-womb-facilities-custody-chain",
    "oce-ri015-confined-space-valve-and-tool-handoff",
)
SATELLITE_PLATFORM_POCKET_PAL_OPS = (
    "habitat-rejection-spares-restock",
    "oce-ri020-inspection-carry-and-sensor-placement",
)

# Synthetic declared-assumption wear-part catalog directed to open-construction-equipment.
# Part masses are NOT imputed (mass_kg stays null, mass_status stays "not_assessed").
WEAR_PART_CATALOG: tuple[dict[str, Any], ...] = (
    {
        "part_category": "actuator_brackets",
        "title": "Actuator & Joint Mounting Brackets",
        "applicable_platforms": ("pocket-pal", "bf-001"),
        "base_rate_per_100_robot_hours": Decimal("0.5"),
        "fabrication_bay_hours_per_part": Decimal("2.5"),
        "workshop_processes": (
            "cnc_milling",
            "deburring_and_dimensional_check",
        ),
        "description": (
            "Concept structural brackets for Pocket Pal limb actuators and BF-001 "
            "loader linkage mounts subject to cyclic load inspection."
        ),
    },
    {
        "part_category": "cable_guides",
        "title": "Harness Clips & Joint Cable Guides",
        "applicable_platforms": ("pocket-pal", "bf-001"),
        "base_rate_per_100_robot_hours": Decimal("1.2"),
        "fabrication_bay_hours_per_part": Decimal("0.5"),
        "workshop_processes": (
            "polymer_printing_or_machining",
            "harness_clearance_check",
        ),
        "description": (
            "Routing clips and flex-relief cable guides protecting joint harnesses "
            "and microgravity umbilical tethers."
        ),
    },
    {
        "part_category": "dust_seals",
        "title": "Joint Bellows, Wipers & Dust-Exclusion Seals",
        "applicable_platforms": ("pocket-pal", "bf-001"),
        "base_rate_per_100_robot_hours": Decimal("1.5"),
        "fabrication_bay_hours_per_part": Decimal("1.0"),
        "workshop_processes": (
            "seal_cutting_or_molding",
            "dust_ingress_bench_check",
        ),
        "description": (
            "Rotary/linear joint dust seals, wipers, and moisture barriers; primary "
            "wear driver under abrasive lunar regolith and Martian dust storms."
        ),
    },
    {
        "part_category": "gripper_pads",
        "title": "End-Effector Inert-Tote Gripper Pads",
        "applicable_platforms": ("pocket-pal",),
        "base_rate_per_100_robot_hours": Decimal("2.0"),
        "fabrication_bay_hours_per_part": Decimal("0.75"),
        "workshop_processes": (
            "elastomer_molding_or_trimming",
            "fixture_fit_check",
        ),
        "description": (
            "Replaceable friction contact pads on Pocket Pal inert tote/tool "
            "grippers (Pocket Pal operating hours only; BF-001 has no humanoid gripper)."
        ),
    },
)

# Deterministic 7-site fleet operating envelope and wear-rate definitions.
SITE_FLEET_PROFILES: dict[str, dict[str, Any]] = {
    "earth-subsurface": {
        "applicability": "applicable",
        "resource_status": "derived",
        "pocket_pal_mode": "full_registry",
        "pocket_pal_factor": Decimal("1.0"),
        "pocket_pal_subset_ops": None,
        "bf001_mode": "full_ledger",
        "bf001_factor": Decimal("1.0"),
        "local_crew_supervision_ratio": Decimal("1.0"),
        "remote_supervision": False,
        "applicability_note": (
            "Priority integrated Earth subsurface bunker and dry-yard profile (1.0 g): "
            "full derived two-platform simulation-only fleet (Pocket Pal 12 registered ops "
            "= 6.0 h/day + BF-001 7-day recurring ledger = 1.671429 h/day; total 7.671429 "
            "robot-h/day, 20.380952 kWh/day, 7.671429 local crew-h/day)."
        ),
        "wear_multipliers": {
            "actuator_brackets": Decimal("1.0"),
            "cable_guides": Decimal("1.0"),
            "dust_seals": Decimal("1.0"),
            "gripper_pads": Decimal("1.0"),
        },
        "wear_rationale": {
            "actuator_brackets": "Baseline 1.0 g enclosed bunker and dry-yard cyclic load factor (1.0x).",
            "cable_guides": "Baseline terrestrial ambient harness wear factor (1.0x).",
            "dust_seals": "Baseline terrestrial bunker and outdoor dry-yard dust exposure (1.0x).",
            "gripper_pads": "Baseline Pocket Pal inert tote and tool handoff contact wear (1.0x).",
        },
    },
    "moon-subsurface": {
        "applicability": "limited_envelope",
        "resource_status": "declared_assumption",
        "pocket_pal_mode": "derated_registry",
        "pocket_pal_factor": Decimal("0.80"),
        "pocket_pal_subset_ops": None,
        "bf001_mode": "derated_ledger",
        "bf001_factor": Decimal("0.65"),
        "local_crew_supervision_ratio": Decimal("1.0"),
        "remote_supervision": False,
        "applicability_note": (
            "Priority integrated Moon subsurface profile (0.165 g, external vacuum, "
            "abrasive electrostatic regolith, lunar-night darkness energy-spill boundary): "
            "both concept platforms apply across all four zones under a declared-assumption "
            "reduced-gravity and dust-seal inspection derate (Pocket Pal 0.80x = 4.8 h/day, "
            "BF-001 0.65x = 1.086429 h/day; total 5.886429 robot-h/day) with elevated "
            "dust-seal spares demand in examples/settlement-002/spares-requests.json."
        ),
        "wear_multipliers": {
            "actuator_brackets": Decimal("1.0"),
            "cable_guides": Decimal("1.2"),
            "dust_seals": Decimal("2.5"),
            "gripper_pads": Decimal("1.25"),
        },
        "wear_rationale": {
            "actuator_brackets": "Conservative 1.0x factor under 0.165 g static load plus airlock thermal cycling.",
            "cable_guides": "1.2x flex-fatigue factor for lunar airlock and exterior thermal excursions.",
            "dust_seals": "2.5x peak wear multiplier driven by sharp abrasive electrostatic lunar regolith.",
            "gripper_pads": "1.25x contact abrasion multiplier from regolith trace transfer on airlock totes.",
        },
    },
    "mars-subsurface": {
        "applicability": "limited_envelope",
        "resource_status": "declared_assumption",
        "pocket_pal_mode": "derated_registry",
        "pocket_pal_factor": Decimal("0.85"),
        "pocket_pal_subset_ops": None,
        "bf001_mode": "derated_ledger",
        "bf001_factor": Decimal("0.75"),
        "local_crew_supervision_ratio": Decimal("1.0"),
        "remote_supervision": False,
        "applicability_note": (
            "Priority integrated Mars subsurface profile (0.38 g, thin CO2 exterior, "
            "fine iron-oxide dust and dust-storm energy-spill attenuation): both concept "
            "platforms apply across all four zones under a declared-assumption reduced-gravity "
            "and dust-seal inspection derate (Pocket Pal 0.85x = 5.1 h/day, BF-001 0.75x "
            "= 1.253572 h/day; total 6.353572 robot-h/day) with elevated dust-seal spares "
            "demand in examples/settlement-002/spares-requests.json."
        ),
        "wear_multipliers": {
            "actuator_brackets": Decimal("1.0"),
            "cable_guides": Decimal("1.1"),
            "dust_seals": Decimal("2.0"),
            "gripper_pads": Decimal("1.15"),
        },
        "wear_rationale": {
            "actuator_brackets": "Conservative 1.0x structural load factor at 0.38 g with surface dust loading.",
            "cable_guides": "1.1x thermal and fine-dust harness wear factor.",
            "dust_seals": "2.0x wear multiplier for fine Martian iron-oxide dust ingress during dust-storm cycles.",
            "gripper_pads": "1.15x surface abrasion factor from fine Martian dust on field totes.",
        },
    },
    "earth-underwater": {
        "applicability": "limited_envelope",
        "resource_status": "derived",
        "pocket_pal_mode": "full_registry",
        "pocket_pal_factor": Decimal("1.0"),
        "pocket_pal_subset_ops": None,
        "bf001_mode": "excluded",
        "bf001_factor": Decimal("0.0"),
        "local_crew_supervision_ratio": Decimal("1.0"),
        "remote_supervision": False,
        "applicability_note": (
            "Comparative pressurized subsea habitat (1.0 g, interruptible surface umbilical): "
            "limited to indoor Pocket Pal operations derived directly from all 12 registered "
            "Pocket Pal operations (12 * 0.5 h = 6.0 robot-h/day, 12.0 kWh/day, 6.0 local "
            "crew-h/day); heavy outdoor tracked BF-001 is excluded inside the subsea envelope."
        ),
        "wear_multipliers": {
            "actuator_brackets": Decimal("1.0"),
            "cable_guides": Decimal("1.1"),
            "dust_seals": Decimal("1.2"),
            "gripper_pads": Decimal("1.1"),
        },
        "wear_rationale": {
            "actuator_brackets": "1.0x indoor pressurized subsea deck loading (Pocket Pal only; BF-001 excluded).",
            "cable_guides": "1.1x humid pressurized cabin harness routing wear.",
            "dust_seals": "1.2x humidity and condensation barrier wiper wear inside pressurized subsea hull.",
            "gripper_pads": "1.1x humid cabin handling surface wear.",
        },
    },
    "sky-island": {
        "applicability": "limited_envelope",
        "resource_status": "derived",
        "pocket_pal_mode": "full_registry",
        "pocket_pal_factor": Decimal("1.0"),
        "pocket_pal_subset_ops": None,
        "bf001_mode": "excluded",
        "bf001_factor": Decimal("0.0"),
        "local_crew_supervision_ratio": Decimal("1.0"),
        "remote_supervision": False,
        "applicability_note": (
            "Comparative high-altitude sky-island habitat (1.0 g, intermittent wind and "
            "condensation): limited to indoor Pocket Pal operations derived directly from "
            "all 12 registered Pocket Pal operations (12 * 0.5 h = 6.0 robot-h/day, "
            "12.0 kWh/day, 6.0 local crew-h/day); heavy outdoor tracked BF-001 is excluded "
            "on the confined elevated platform."
        ),
        "wear_multipliers": {
            "actuator_brackets": Decimal("1.0"),
            "cable_guides": Decimal("1.05"),
            "dust_seals": Decimal("1.1"),
            "gripper_pads": Decimal("1.0"),
        },
        "wear_rationale": {
            "actuator_brackets": "1.0x indoor elevated deck loading (Pocket Pal only; BF-001 excluded).",
            "cable_guides": "1.05x wind-vibration and condensation interior routing wear.",
            "dust_seals": "1.1x atmospheric condensation moisture-wiper wear.",
            "gripper_pads": "1.0x indoor inert tote and bench handling wear.",
        },
    },
    "orbital-station": {
        "applicability": "limited_envelope",
        "resource_status": "declared_assumption",
        "pocket_pal_mode": "microgravity_workstation_subset",
        "pocket_pal_factor": Decimal("0.5"),
        "pocket_pal_subset_ops": ORBITAL_STATION_POCKET_PAL_OPS,
        "bf001_mode": "excluded",
        "bf001_factor": Decimal("0.0"),
        "local_crew_supervision_ratio": Decimal("1.0"),
        "remote_supervision": False,
        "applicability_note": (
            "Comparative ISS-like orbital station (0.0 g pressurized microgravity): zero-g "
            "locomotion precludes bipedal walking and heavy tracked BF-001; limited to a "
            "declared-assumption anchored/tethered Pocket Pal workstation manipulation "
            "subset (6 registered indoor/bench ops * 0.5 h = 3.0 robot-h/day, 6.0 kWh/day, "
            "3.0 onboard crew-h/day under 1:1 supervision)."
        ),
        "wear_multipliers": {
            "actuator_brackets": Decimal("0.75"),
            "cable_guides": Decimal("1.15"),
            "dust_seals": Decimal("0.5"),
            "gripper_pads": Decimal("1.0"),
        },
        "wear_rationale": {
            "actuator_brackets": "0.75x reduced gravitational shock loading on anchored 0.0 g workstation brackets.",
            "cable_guides": "1.15x wear on anchored workstation tether and umbilical routing clips.",
            "dust_seals": "0.5x filtered pressurized microgravity cabin environment with minimal abrasive dust.",
            "gripper_pads": "1.0x nominal anchored manipulation contact pad wear.",
        },
    },
    "satellite-platform": {
        "applicability": "limited_envelope",
        "resource_status": "declared_assumption",
        "pocket_pal_mode": "microgravity_teleop_servicing_subset",
        "pocket_pal_factor": Decimal("2") / Decimal("12"),
        "pocket_pal_subset_ops": SATELLITE_PLATFORM_POCKET_PAL_OPS,
        "bf001_mode": "excluded",
        "bf001_factor": Decimal("0.0"),
        "local_crew_supervision_ratio": Decimal("0.0"),
        "remote_supervision": True,
        "applicability_note": (
            "Comparative uncrewed/periodically tended satellite platform (0.0 g microgravity, "
            "eclipse cycling): zero-g locomotion precludes bipedal walking and heavy tracked "
            "BF-001; limited to a declared-assumption periodic tethered/teleoperated servicing "
            "envelope (2 registered servicing ops * 0.5 h = 1.0 robot-h/day, 2.0 kWh/day) "
            "with 0.0 local resident crew-h/day (1.0 h/day mandatory remote ground/station "
            "teleoperation supervision; zero unsupervised autonomy)."
        ),
        "wear_multipliers": {
            "actuator_brackets": Decimal("0.75"),
            "cable_guides": Decimal("1.25"),
            "dust_seals": Decimal("0.5"),
            "gripper_pads": Decimal("1.0"),
        },
        "wear_rationale": {
            "actuator_brackets": "0.75x reduced gravitational shock loading on periodic tethered 0.0 g servicing arms.",
            "cable_guides": "1.25x eclipse thermal-cycling and tether-routing fatigue factor.",
            "dust_seals": "0.5x non-regolith orbital servicing environment; thermal wiper inspection still required.",
            "gripper_pads": "1.0x nominal tethered servicing grasp contact pad wear.",
        },
    },
}

SPARES_LEDGER_NOTICE = (
    "Synthetic AI-assisted personal hobby/learning simulation-only multi-site robot "
    "fleet operations and fabrication-spares request ledger directed to "
    "open-construction-equipment (fabrication-yard). Quantifies illustrative recurring "
    "wear-part fabrication_bay_time (hours/week) without imputing unmeasured part masses "
    "(consumables_kg_per_day remains not_assessed). simulation_only=true, "
    "physical_operation_authorized=false, fabrication_release=false, "
    "eligible_for_fabrication=false, manufacturing_release=false, "
    "human_review_required=true, BG-001..015 remain UNRESOLVED, and sustainability "
    "remains not_assessed."
)


def _resolve_v2_input_paths(
    repo_root: Path,
    scenario_path: Path | None,
    registry_path: Path | None,
    operating_cycles_path: Path | None,
    sweep_report_path: Path | None,
) -> tuple[Path, Path, Path, Path]:
    root = Path(repo_root).resolve()
    return (
        Path(scenario_path) if scenario_path is not None else root / DEFAULT_SCENARIO_V2_RELPATH,
        Path(registry_path) if registry_path is not None else root / DEFAULT_REGISTRY_RELPATH,
        (
            Path(operating_cycles_path)
            if operating_cycles_path is not None
            else root / DEFAULT_OPERATING_CYCLES_RELPATH
        ),
        (
            Path(sweep_report_path)
            if sweep_report_path is not None
            else root / DEFAULT_SWEEP_REPORT_RELPATH
        ),
    )


def _load_scenario_v2(path: Path) -> tuple[dict[str, Any], str]:
    scenario, digest = _load_json_object(path, "settlement-002 scenario")
    if scenario.get("schema") != SCENARIO_V2_SCHEMA:
        raise TaskContractError(f"settlement-002 scenario schema must be {SCENARIO_V2_SCHEMA}")
    scenario_id = _text(scenario.get("scenario_id"), "scenario.scenario_id")
    if scenario.get("synthetic") is not True:
        raise TaskContractError("scenario.synthetic must be true")
    _text(scenario.get("disclaimer"), "scenario.disclaimer")

    horizon_days = scenario.get("horizon_days")
    if isinstance(horizon_days, bool) or not isinstance(horizon_days, int) or horizon_days <= 0:
        raise TaskContractError("scenario.horizon_days must be a positive integer")

    pop = _object(scenario.get("population"), "scenario.population")
    residents = pop.get("residents")
    if isinstance(residents, bool) or not isinstance(residents, int) or residents <= 0:
        raise TaskContractError("scenario.population.residents must be a positive integer")

    resources = _list(scenario.get("resources"), "scenario.resources")
    if (
        not resources
        or not all(isinstance(r, str) and r.strip() for r in resources)
        or len(set(resources)) != len(resources)
    ):
        raise TaskContractError("scenario.resources must be a non-empty list of unique strings")

    raw_sites = _list(scenario.get("sites"), "scenario.sites")
    if not raw_sites:
        raise TaskContractError("scenario.sites must be a non-empty list")
    sites_by_id: dict[str, dict[str, Any]] = {}
    site_order: list[str] = []
    for index, raw_site in enumerate(raw_sites):
        site = _object(raw_site, f"scenario.sites[{index}]")
        sid = _text(site.get("site_id"), f"scenario.sites[{index}].site_id")
        if sid in sites_by_id:
            raise TaskContractError(f"duplicate scenario site_id: {sid}")
        title = _text(site.get("title"), f"scenario.sites[{index}].title")
        tier = _text(site.get("tier"), f"scenario.sites[{index}].tier")
        if tier not in VALID_SITE_TIERS:
            raise TaskContractError(
                f"scenario.sites[{index}].tier must be one of {sorted(VALID_SITE_TIERS)}"
            )
        gravity_g = _dec(site.get("gravity_g"), f"scenario.sites[{index}].gravity_g", allow_zero=True)
        atmosphere_mode = _text(site.get("atmosphere_mode"), f"scenario.sites[{index}].atmosphere_mode")
        resupply_mode = _text(site.get("resupply_mode"), f"scenario.sites[{index}].resupply_mode")
        source_fixture = _text(site.get("source_fixture"), f"scenario.sites[{index}].source_fixture")
        sites_by_id[sid] = {
            "site_id": sid,
            "title": title,
            "tier": tier,
            "gravity_g": float(gravity_g),
            "atmosphere_mode": atmosphere_mode,
            "resupply_mode": resupply_mode,
            "source_fixture": source_fixture,
        }
        site_order.append(sid)

    deferred_sites = _list(scenario.get("deferred_sites"), "scenario.deferred_sites")
    for index, raw_def in enumerate(deferred_sites):
        item = _object(raw_def, f"scenario.deferred_sites[{index}]")
        for key in ("site_id", "status", "boundary_ref", "reason"):
            _text(item.get(key), f"scenario.deferred_sites[{index}].{key}")

    zones = _list(scenario.get("zones"), "scenario.zones")
    zone_map: dict[str, set[str]] = {}
    for index, raw_zone in enumerate(zones):
        zone = _object(raw_zone, f"scenario.zones[{index}]")
        zid = _text(zone.get("zone_id"), f"scenario.zones[{index}].zone_id")
        repos = _list(zone.get("repos"), f"scenario.zones[{index}].repos")
        if zid in zone_map:
            raise TaskContractError(f"duplicate scenario zone_id: {zid}")
        zone_map[zid] = {_text(r, f"scenario.zones[{index}].repos[]") for r in repos}
    if ZONE_ID not in zone_map or REPO_NAME not in zone_map[ZONE_ID]:
        raise TaskContractError(
            f"scenario.zones must declare repo {REPO_NAME!r} under zone {ZONE_ID!r}"
        )

    services = _list(scenario.get("services"), "scenario.services")
    service_ids: set[str] = set()
    for index, raw_svc in enumerate(services):
        svc = _object(raw_svc, f"scenario.services[{index}]")
        svcid = _text(svc.get("service_id"), f"scenario.services[{index}].service_id")
        if svcid in service_ids:
            raise TaskContractError(f"duplicate scenario service_id: {svcid}")
        service_ids.add(svcid)

    return {
        "raw": scenario,
        "scenario_id": scenario_id,
        "horizon_days": horizon_days,
        "residents": residents,
        "resources": list(resources),
        "site_order": site_order,
        "sites_by_id": sites_by_id,
        "deferred_sites": list(deferred_sites),
        "zone_map": zone_map,
        "service_ids": service_ids,
    }, digest


def _allocate_site_pools(
    *,
    platform_pools: dict[str, dict[str, Any]],
    zone_operations: dict[str, list[str]],
    baseline_hours_by_zone: dict[str, Decimal],
    validated_requests: list[dict[str, Any]],
) -> dict[str, Any]:
    """Allocate a site's platform pools across requesting zones using settlement-001 priority rules."""
    ordered_requests = sorted(validated_requests, key=lambda r: (r["priority"], r["zone_id"]))
    remaining: dict[str, Decimal] = {
        pid: pool["available_hours_per_day"] for pid, pool in platform_pools.items()
    }
    allocated_by_platform_total: dict[str, Decimal] = {pid: ZERO for pid in platform_pools}

    zone_rows: list[dict[str, Any]] = []
    total_requested = ZERO
    total_allocated = ZERO
    total_deficit = ZERO

    for req in ordered_requests:
        zone_id = req["zone_id"]
        requested = req["requested_hours_per_day"]
        total_requested = _q6(total_requested + requested)

        eligible_pids = sorted(
            (
                pid
                for pid, pool in platform_pools.items()
                if zone_id in pool["eligible_zones"] and not pool["excluded"]
            ),
            key=lambda pid: (len(platform_pools[pid]["eligible_zones"]), pid),
        )

        need_left = requested
        alloc_by_platform: dict[str, float] = {pid: 0.0 for pid in eligible_pids}
        zone_allocated = ZERO

        for pid in eligible_pids:
            if need_left <= ZERO:
                break
            avail = remaining[pid]
            if avail <= ZERO:
                continue
            take = _q6(avail if avail <= need_left else need_left)
            remaining[pid] = _q6(remaining[pid] - take)
            allocated_by_platform_total[pid] = _q6(allocated_by_platform_total[pid] + take)
            alloc_by_platform[pid] = _to_float(take)
            zone_allocated = _q6(zone_allocated + take)
            need_left = _q6(need_left - take)

        deficit = _q6(requested - zone_allocated)
        total_allocated = _q6(total_allocated + zone_allocated)
        total_deficit = _q6(total_deficit + deficit)

        if requested == ZERO:
            fulfillment = 1.0
            status = "zero_request"
        elif deficit == ZERO:
            fulfillment = 1.0
            status = "fulfilled"
        elif zone_allocated > ZERO:
            fulfillment = _to_float(zone_allocated / requested)
            status = "partial_deficit"
        else:
            fulfillment = 0.0
            status = "unmet_deficit"

        ops_for_zone = zone_operations.get(zone_id, [])
        zone_rows.append(
            {
                "zone_id": zone_id,
                "priority": req["priority"],
                "registry_domain": ZONE_TO_DOMAIN.get(zone_id),
                "active_operation_count": len(ops_for_zone),
                "active_operation_ids": list(ops_for_zone),
                "eligible_platforms": eligible_pids,
                "site_baseline_hours_per_day": _to_float(baseline_hours_by_zone.get(zone_id, ZERO)),
                "requested_hours_per_day": _to_float(requested),
                "allocated_hours_per_day": _to_float(zone_allocated),
                "allocated_by_platform": alloc_by_platform,
                "deficit_hours_per_day": _to_float(deficit),
                "fulfillment_fraction": fulfillment,
                "status": status,
                "rationale": req["rationale"],
            }
        )

    total_available = _q6(
        sum((pool["available_hours_per_day"] for pool in platform_pools.values()), ZERO)
    )
    total_unallocated = _q6(total_available - total_allocated)

    if total_deficit == ZERO and total_unallocated == ZERO:
        overall_status = "balanced"
    elif total_deficit == ZERO and total_unallocated > ZERO:
        overall_status = "surplus"
    elif total_deficit > ZERO and total_unallocated == ZERO:
        overall_status = "deficit"
    else:
        overall_status = "constrained_deficit"

    by_platform_summary: dict[str, dict[str, Any]] = {}
    for pid in sorted(platform_pools):
        pool = platform_pools[pid]
        by_platform_summary[pid] = {
            "platform_class": pool["platform_class"],
            "mode": pool["mode"],
            "excluded": pool["excluded"],
            "availability_factor": _to_float(pool["availability_factor"]),
            "active_operation_count": pool["operation_count"],
            "eligible_zones": list(pool["eligible_zones"]),
            "available_hours_per_day": _to_float(pool["available_hours_per_day"]),
            "allocated_hours_per_day": _to_float(allocated_by_platform_total[pid]),
            "unallocated_hours_per_day": _to_float(remaining[pid]),
            "electricity_kwh_per_day": _to_float(pool["electricity_kwh_per_day"]),
        }

    return {
        "overall_status": overall_status,
        "summary": {
            "total_available_hours_per_day": _to_float(total_available),
            "total_requested_hours_per_day": _to_float(total_requested),
            "total_allocated_hours_per_day": _to_float(total_allocated),
            "total_unallocated_hours_per_day": _to_float(total_unallocated),
            "total_deficit_hours_per_day": _to_float(total_deficit),
            "requesting_zone_count": len(zone_rows),
            "fulfilled_zone_count": sum(1 for r in zone_rows if r["status"] == "fulfilled"),
            "zero_request_zone_count": sum(1 for r in zone_rows if r["status"] == "zero_request"),
            "deficit_zone_count": sum(
                1 for r in zone_rows if r["status"] in ("partial_deficit", "unmet_deficit")
            ),
        },
        "by_platform": by_platform_summary,
        "zones": zone_rows,
    }


def _load_platform_ops_by_zone(registry_path: Path) -> dict[str, dict[str, list[str]]]:
    """Return ``{platform_id: {zone_id: [operation_id, ...]}}`` directly from the registry."""
    from .settlement import DOMAIN_TO_ZONE

    registry, _ = _load_json_object(registry_path, "robot-operations registry")
    result: dict[str, dict[str, list[str]]] = {
        "pocket-pal": {zone: [] for zone in CANONICAL_REQUESTING_ZONES},
        "bf-001": {zone: [] for zone in CANONICAL_REQUESTING_ZONES},
    }
    for index, raw_op in enumerate(_list(registry.get("operations"), "registry.operations")):
        row = _object(raw_op, f"registry.operations[{index}]")
        pid = _text(row.get("platform_id"), f"registry.operations[{index}].platform_id")
        domain = _text(row.get("domain"), f"registry.operations[{index}].domain")
        op_id = _text(row.get("operation_id"), f"registry.operations[{index}].operation_id")
        zone = DOMAIN_TO_ZONE[domain]
        result.setdefault(pid, {z: [] for z in CANONICAL_REQUESTING_ZONES})[zone].append(op_id)
    return result


def _compute_site_state(
    *,
    site_meta: dict[str, Any],
    horizon_days: int,
    cap: dict[str, Any],
    platform_ops_by_zone: dict[str, dict[str, list[str]]],
    valid_zones: set[str],
    zone_requests: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    site_id = site_meta["site_id"]
    cfg = SITE_FLEET_PROFILES.get(site_id)
    if cfg is None:
        raise TaskContractError(f"no multi-site robotics fleet profile configured for site {site_id!r}")

    pp = cap["pocket_pal"]
    bf = cap["bf001"]
    base_pools = cap["platform_pools"]

    # Map every registered Pocket Pal operation_id to its settlement zone.
    pp_ops_by_zone_reg = platform_ops_by_zone.get("pocket-pal", {})
    bf_ops_by_zone_reg = platform_ops_by_zone.get("bf-001", {})
    op_to_zone: dict[str, str] = {}
    for zone, op_ids in pp_ops_by_zone_reg.items():
        for op_id in op_ids:
            op_to_zone[op_id] = zone

    # Derive site-specific Pocket Pal pool.
    pp_subset = cfg["pocket_pal_subset_ops"]
    pp_factor: Decimal = cfg["pocket_pal_factor"]
    site_pp_ops_by_zone: dict[str, list[str]] = {zone: [] for zone in CANONICAL_REQUESTING_ZONES}
    if pp_subset is not None:
        for op_id in pp_subset:
            if op_id not in op_to_zone:
                raise TaskContractError(
                    f"site {site_id!r} references unregistered Pocket Pal operation {op_id!r}"
                )
            site_pp_ops_by_zone[op_to_zone[op_id]].append(op_id)
        pp_active_op_count = len(pp_subset)
        pp_hours_by_zone = {
            zone: _q6(Decimal(len(site_pp_ops_by_zone[zone])) * pp["cycle_hours"])
            for zone in CANONICAL_REQUESTING_ZONES
        }
        pp_hours = _q6(sum(pp_hours_by_zone.values(), ZERO))
        pp_elec = _q6(Decimal(pp_active_op_count) * pp["cycle_kwh"])
        pp_eligible_zones = sorted(
            zone for zone, ops in site_pp_ops_by_zone.items() if ops
        )
    else:
        for zone in CANONICAL_REQUESTING_ZONES:
            site_pp_ops_by_zone[zone] = list(pp_ops_by_zone_reg.get(zone, []))
        pp_active_op_count = pp["operation_count"]
        pp_hours_by_zone = {
            zone: _q6(Decimal(pp["ops_by_zone"][zone]) * pp["cycle_hours"] * pp_factor)
            for zone in CANONICAL_REQUESTING_ZONES
        }
        pp_hours = _q6(sum(pp_hours_by_zone.values(), ZERO))
        pp_elec = _q6(pp["electricity_kwh_per_day"] * pp_factor)
        pp_eligible_zones = list(base_pools["pocket-pal"]["eligible_zones"])

    # Derive site-specific BF-001 pool.
    bf_factor: Decimal = cfg["bf001_factor"]
    bf_excluded = cfg["bf001_mode"] == "excluded"
    site_bf_ops_by_zone: dict[str, list[str]] = {zone: [] for zone in CANONICAL_REQUESTING_ZONES}
    if bf_excluded:
        bf_hours = ZERO
        bf_elec = ZERO
        bf_active_op_count = 0
        bf_eligible_zones: list[str] = []
        bf_hours_by_zone = {zone: ZERO for zone in CANONICAL_REQUESTING_ZONES}
    else:
        for zone in CANONICAL_REQUESTING_ZONES:
            site_bf_ops_by_zone[zone] = list(bf_ops_by_zone_reg.get(zone, []))
        bf_hours = _q6(bf["hours_per_day"] * bf_factor)
        bf_elec = _q6(bf["charger_input_kwh_per_day"] * bf_factor)
        bf_active_op_count = bf["operation_count"]
        bf_eligible_zones = list(base_pools["bf-001"]["eligible_zones"])
        bf_hours_by_zone = {
            zone: (bf_hours if zone in bf_eligible_zones else ZERO)
            for zone in CANONICAL_REQUESTING_ZONES
        }

    site_zone_ops: dict[str, list[str]] = {
        zone: site_pp_ops_by_zone[zone] + site_bf_ops_by_zone[zone]
        for zone in CANONICAL_REQUESTING_ZONES
    }
    site_baseline_by_zone: dict[str, Decimal] = {
        zone: _q6(pp_hours_by_zone[zone] + bf_hours_by_zone[zone])
        for zone in CANONICAL_REQUESTING_ZONES
    }

    total_robot_hours = _q6(pp_hours + bf_hours)
    total_robot_hours_week = _q6(total_robot_hours * SEVEN)
    total_elec = _q6(pp_elec + bf_elec)
    local_crew_hours = _q6(total_robot_hours * cfg["local_crew_supervision_ratio"])
    remote_supervision_hours = total_robot_hours if cfg["remote_supervision"] else ZERO

    site_platform_pools = {
        "pocket-pal": {
            "platform_id": "pocket-pal",
            "platform_class": base_pools["pocket-pal"]["platform_class"],
            "mode": cfg["pocket_pal_mode"],
            "excluded": False,
            "availability_factor": _q6(pp_factor),
            "operation_count": pp_active_op_count,
            "eligible_zones": pp_eligible_zones,
            "available_hours_per_day": pp_hours,
            "electricity_kwh_per_day": pp_elec,
        },
        "bf-001": {
            "platform_id": "bf-001",
            "platform_class": base_pools["bf-001"]["platform_class"],
            "mode": cfg["bf001_mode"],
            "excluded": bf_excluded,
            "availability_factor": _q6(bf_factor),
            "operation_count": bf_active_op_count,
            "eligible_zones": bf_eligible_zones,
            "available_hours_per_day": bf_hours,
            "electricity_kwh_per_day": bf_elec,
        },
    }

    if zone_requests is None:
        raw_reqs = [
            {
                "zone_id": zone,
                "priority": idx,
                "requested_hours_per_day": _to_float(site_baseline_by_zone[zone]),
                "rationale": (
                    f"Site {site_id!r} baseline allocation for domain {ZONE_TO_DOMAIN[zone]!r} "
                    f"({len(site_zone_ops[zone])} active registered operations)."
                ),
            }
            for idx, zone in enumerate(CANONICAL_REQUESTING_ZONES, 1)
        ]
    else:
        raw_reqs = zone_requests
    validated_reqs = _validate_zone_requests(raw_reqs, valid_zones)
    allocation = _allocate_site_pools(
        platform_pools=site_platform_pools,
        zone_operations=site_zone_ops,
        baseline_hours_by_zone=site_baseline_by_zone,
        validated_requests=validated_reqs,
    )

    # Compute recurring wear-part fabrication requests directed to open-construction-equipment.
    horizon_dec = Decimal(horizon_days)
    spares_rows: list[dict[str, Any]] = []
    site_parts_per_week = ZERO
    site_fab_hours_week = ZERO
    site_fab_hours_day = ZERO
    site_fab_hours_horizon = ZERO

    for part in WEAR_PART_CATALOG:
        cat = part["part_category"]
        applicable_platforms = [
            pid
            for pid in part["applicable_platforms"]
            if not site_platform_pools[pid]["excluded"]
        ]
        app_hours_day = _q6(
            sum(
                (site_platform_pools[pid]["available_hours_per_day"] for pid in applicable_platforms),
                ZERO,
            )
        )
        app_hours_week = _q6(app_hours_day * SEVEN)
        base_rate: Decimal = part["base_rate_per_100_robot_hours"]
        mult: Decimal = cfg["wear_multipliers"][cat]
        fab_per_part: Decimal = part["fabrication_bay_hours_per_part"]

        parts_per_week = _q6((app_hours_week / HUNDRED) * base_rate * mult)
        fab_week = _q6(parts_per_week * fab_per_part)
        fab_day = _q6(fab_week / SEVEN)
        fab_horizon = _q6(fab_week * horizon_dec / SEVEN)

        site_parts_per_week = _q6(site_parts_per_week + parts_per_week)
        site_fab_hours_week = _q6(site_fab_hours_week + fab_week)
        site_fab_hours_day = _q6(site_fab_hours_day + fab_day)
        site_fab_hours_horizon = _q6(site_fab_hours_horizon + fab_horizon)

        spares_rows.append(
            {
                "part_category": cat,
                "title": part["title"],
                "target_repo": TARGET_SPARES_REPO,
                "target_zone": TARGET_SPARES_ZONE,
                "service_id": TARGET_SPARES_SERVICE,
                "applicable_platforms": applicable_platforms,
                "applicable_robot_hours_per_day": _to_float(app_hours_day),
                "applicable_robot_hours_per_week": _to_float(app_hours_week),
                "base_rate_per_100_robot_hours": _to_float(base_rate),
                "site_wear_multiplier": _to_float(mult),
                "expected_parts_per_week": _to_float(parts_per_week),
                "fabrication_bay_hours_per_part": _to_float(fab_per_part),
                "fabrication_bay_hours_per_week": _to_float(fab_week),
                "fabrication_bay_hours_per_day": _to_float(fab_day),
                "fabrication_bay_hours_per_horizon": _to_float(fab_horizon),
                "workshop_processes": list(part["workshop_processes"]),
                "part_mass_kg": None,
                "part_mass_status": "not_assessed",
                "status": "declared_assumption",
                "wear_rationale": cfg["wear_rationale"][cat],
            }
        )

    dominant = max(
        spares_rows,
        key=lambda row: (Decimal(str(row["fabrication_bay_hours_per_week"])), row["part_category"]),
    )

    return {
        "site_meta": site_meta,
        "cfg": cfg,
        "pp_active_op_count": pp_active_op_count,
        "pp_hours": pp_hours,
        "pp_elec": pp_elec,
        "pp_hours_by_zone": pp_hours_by_zone,
        "bf_excluded": bf_excluded,
        "bf_hours": bf_hours,
        "bf_elec": bf_elec,
        "total_robot_hours": total_robot_hours,
        "total_robot_hours_week": total_robot_hours_week,
        "total_elec": total_elec,
        "local_crew_hours": local_crew_hours,
        "remote_supervision_hours": remote_supervision_hours,
        "allocation": allocation,
        "spares_rows": spares_rows,
        "spares_totals": {
            "expected_parts_per_week": _to_float(site_parts_per_week),
            "fabrication_bay_hours_per_week": _to_float(site_fab_hours_week),
            "fabrication_bay_hours_per_day": _to_float(site_fab_hours_day),
            "fabrication_bay_hours_per_horizon": _to_float(site_fab_hours_horizon),
            "dominant_part_category": dominant["part_category"],
            "dominant_part_hours_per_week": dominant["fabrication_bay_hours_per_week"],
            "part_mass_status": "not_assessed",
        },
        "spares_totals_dec": {
            "fabrication_bay_hours_per_week": site_fab_hours_week,
            "fabrication_bay_hours_per_horizon": site_fab_hours_horizon,
        },
    }


def _build_site_profile_v2(
    state: dict[str, Any],
    cap: dict[str, Any],
    canonical_resources: list[str],
) -> dict[str, Any]:
    site_meta = state["site_meta"]
    site_id = site_meta["site_id"]
    cfg = state["cfg"]
    pp = cap["pocket_pal"]
    bf = cap["bf001"]
    status = cfg["resource_status"]

    derived_source_ref = (
        f"{DEFAULT_REGISTRY_RELPATH}, {DEFAULT_OPERATING_CYCLES_RELPATH}, "
        f"{DEFAULT_SWEEP_REPORT_RELPATH}"
    )
    pocket_pal_only_source_ref = f"{DEFAULT_REGISTRY_RELPATH}, {DEFAULT_SWEEP_REPORT_RELPATH}"
    spares_source_ref = f"{derived_source_ref}, {DEFAULT_SPARES_LEDGER_RELPATH}"

    if site_id == "earth-subsurface":
        elec_basis = (
            f"Daily recurring modeled robot electrical demand: {pp['operation_count']} registered "
            f"Pocket Pal operations * {_fmt_dec(pp['cycle_kwh'])} kWh/cycle "
            f"({_fmt_dec(state['pp_elec'])} kWh/day; no unmodeled Pocket Pal charger loss imputed) "
            f"plus BF-001 recurring daily charger input {_fmt_dec(state['bf_elec'])} kWh/day "
            f"({_fmt_dec(bf['delivered_kwh_per_day'])} kWh/day delivered at "
            f"{_fmt_dec(bf['charging_efficiency'])} efficiency over {bf['days']} days; one-time "
            f"construction energy excluded) = {_fmt_dec(state['total_elec'])} kWh/day."
        )
        robot_basis = (
            f"Daily simulation-only robot operating hours supplied across requesting zones: "
            f"{pp['operation_count']} registered Pocket Pal operations * "
            f"{_fmt_dec(pp['cycle_minutes'])} min/60 ({_fmt_dec(pp['cycle_hours'])} h/cycle) = "
            f"{_fmt_dec(state['pp_hours'])} h/day plus BF-001 recurring outdoor operating ledger "
            f"{_fmt_dec(state['bf_hours'])} h/day (farm) = {_fmt_dec(state['total_robot_hours'])} "
            f"h/day; simulation-only, no physical operation authorized."
        )
        crew_basis = (
            f"Daily local human supervision/review hours under the mandatory 1:1 oversight "
            f"boundary (all {cap['operation_count']}/{cap['operation_count']} registry ops keep "
            f"human_review_required=true and physical_operation_authorized=false; BG-001..015 "
            f"UNRESOLVED): 1.0 crew-h per robot-h = {_fmt_dec(state['local_crew_hours'])} h/day; "
            f"unmodeled hardware repair hours are not imputed."
        )
        num_source_ref = derived_source_ref
    elif site_id in ("moon-subsurface", "mars-subsurface"):
        pp_f = _fmt_dec(cfg["pocket_pal_factor"])
        bf_f = _fmt_dec(cfg["bf001_factor"])
        env_label = (
            "0.165 g abrasive lunar regolith dust-seal inspection and lunar-night energy-spill"
            if site_id == "moon-subsurface"
            else "0.38 g fine Martian dust-seal inspection and dust-storm energy-spill"
        )
        elec_basis = (
            f"Declared-assumption daily electrical charging demand under {env_label} derate: "
            f"Pocket Pal {pp_f}x * {_fmt_dec(pp['electricity_kwh_per_day'])} kWh/day "
            f"({_fmt_dec(state['pp_elec'])} kWh/day) + BF-001 {bf_f}x * "
            f"{_fmt_dec(bf['charger_input_kwh_per_day'])} kWh/day "
            f"({_fmt_dec(state['bf_elec'])} kWh/day) = {_fmt_dec(state['total_elec'])} kWh/day "
            f"(one-time construction energy excluded)."
        )
        robot_basis = (
            f"Declared-assumption simulation-only robot operating hours under {env_label} derate: "
            f"Pocket Pal {pp_f}x * {_fmt_dec(pp['hours_per_day'])} h/day "
            f"({_fmt_dec(state['pp_hours'])} h/day) + BF-001 {bf_f}x * "
            f"{_fmt_dec(bf['hours_per_day'])} h/day ({_fmt_dec(state['bf_hours'])} h/day) = "
            f"{_fmt_dec(state['total_robot_hours'])} h/day; companion spares demand is quantified "
            f"in {DEFAULT_SPARES_LEDGER_RELPATH}."
        )
        crew_basis = (
            f"Declared-assumption local human supervision hours under the mandatory 1:1 oversight "
            f"boundary (human_review_required=true, physical_operation_authorized=false, "
            f"BG-001..015 UNRESOLVED): 1.0 crew-h per derated robot-h = "
            f"{_fmt_dec(state['local_crew_hours'])} h/day; physical repair labor is not imputed."
        )
        num_source_ref = spares_source_ref
    elif site_id in ("earth-underwater", "sky-island"):
        env_label = (
            "pressurized subsea interior"
            if site_id == "earth-underwater"
            else "confined high-altitude sky-island interior"
        )
        elec_basis = (
            f"Derived indoor Pocket Pal electrical demand ({env_label}; heavy outdoor tracked "
            f"BF-001 excluded): {pp['operation_count']} registered Pocket Pal operations * "
            f"{_fmt_dec(pp['cycle_kwh'])} kWh/cycle = {_fmt_dec(state['total_elec'])} kWh/day "
            f"(no unmodeled charger loss imputed)."
        )
        robot_basis = (
            f"Derived indoor simulation-only Pocket Pal operating hours ({env_label}; heavy "
            f"outdoor tracked BF-001 excluded): {pp['operation_count']} registered Pocket Pal "
            f"operations * {_fmt_dec(pp['cycle_minutes'])} min/60 ({_fmt_dec(pp['cycle_hours'])} "
            f"h/cycle) = {_fmt_dec(state['total_robot_hours'])} h/day across four indoor zones."
        )
        crew_basis = (
            f"Derived local human supervision hours under the mandatory 1:1 oversight boundary "
            f"for indoor Pocket Pal tasks (BF-001 excluded; human_review_required=true, "
            f"physical_operation_authorized=false): 1.0 crew-h per robot-h = "
            f"{_fmt_dec(state['local_crew_hours'])} h/day."
        )
        num_source_ref = pocket_pal_only_source_ref
    elif site_id == "orbital-station":
        elec_basis = (
            f"Declared-assumption electrical demand for the anchored/tethered microgravity "
            f"Pocket Pal workstation manipulation subset (zero-g bipedal locomotion and BF-001 "
            f"excluded): {state['pp_active_op_count']} registered bench/maintenance operations * "
            f"{_fmt_dec(pp['cycle_kwh'])} kWh/cycle = {_fmt_dec(state['total_elec'])} kWh/day."
        )
        robot_basis = (
            f"Declared-assumption anchored/tethered microgravity workstation manipulation subset "
            f"(0.0 g; bipedal walking inapplicable and BF-001 excluded): "
            f"{state['pp_active_op_count']} registered Pocket Pal operations * "
            f"{_fmt_dec(pp['cycle_hours'])} h/cycle = {_fmt_dec(state['total_robot_hours'])} "
            f"h/day across anchored life-support, bio-lab, and fabrication-yard workstations."
        )
        crew_basis = (
            f"Declared-assumption onboard station crew supervision hours under the mandatory 1:1 "
            f"oversight boundary for anchored workstation manipulation (human_review_required=true, "
            f"physical_operation_authorized=false): 1.0 onboard crew-h per robot-h = "
            f"{_fmt_dec(state['local_crew_hours'])} h/day."
        )
        num_source_ref = f"{pocket_pal_only_source_ref}, {DEFAULT_SPARES_LEDGER_RELPATH}"
    elif site_id == "satellite-platform":
        elec_basis = (
            f"Declared-assumption electrical demand for periodic tethered/teleoperated "
            f"microgravity servicing (0.0 g eclipse-cycled platform; bipedal walking and BF-001 "
            f"excluded): {state['pp_active_op_count']} registered servicing operations * "
            f"{_fmt_dec(pp['cycle_kwh'])} kWh/cycle = {_fmt_dec(state['total_elec'])} kWh/day."
        )
        robot_basis = (
            f"Declared-assumption periodic tethered/teleoperated microgravity servicing envelope "
            f"(0.0 g; bipedal walking inapplicable and BF-001 excluded): "
            f"{state['pp_active_op_count']} registered Pocket Pal servicing operations * "
            f"{_fmt_dec(pp['cycle_hours'])} h/cycle = {_fmt_dec(state['total_robot_hours'])} "
            f"h/day across tethered life-support thermal and fabrication-yard sensor tasks."
        )
        crew_basis = (
            f"Declared-assumption local resident crew supervision demand on the uncrewed/tended "
            f"satellite platform = 0.0 local resident crew-h/day; mandatory 1:1 human-in-the-loop "
            f"supervision ({_fmt_dec(state['remote_supervision_hours'])} h/day; "
            f"human_review_required=true, physical_operation_authorized=false, zero unsupervised "
            f"autonomy) is performed via remote ground/station teleoperation."
        )
        num_source_ref = f"{pocket_pal_only_source_ref}, {DEFAULT_SPARES_LEDGER_RELPATH}"
    else:
        raise TaskContractError(f"unhandled site_id while building site profile: {site_id!r}")

    spares_wk = _fmt_dec(state["spares_totals_dec"]["fabrication_bay_hours_per_week"])
    resource_map = {
        "electricity_kwh_per_day": {
            "resource": "electricity_kwh_per_day",
            "direction": "demand",
            "value": _to_float(state["total_elec"]),
            "status": status,
            "basis": elec_basis,
            "source_ref": num_source_ref,
        },
        "water_l_per_day": {
            "resource": "water_l_per_day",
            "direction": "demand",
            "value": None,
            "status": "not_assessed",
            "basis": (
                "humanoid-robotics models electromechanical robot concepts and inert logistics "
                "custody only and does not model robotics bay process or cooling water; water "
                "budgets remain owned by habitat-resource-sandbox and rural-florida-agriculture "
                "(not imputed)."
            ),
            "source_ref": "docs/architecture.md",
        },
        "floor_area_m2": {
            "resource": "floor_area_m2",
            "direction": "demand",
            "value": None,
            "status": "not_assessed",
            "basis": (
                "robots/pocket-pal/profile.json and examples/inert-transfer-variants.json record "
                "symbolic workspace classes (mobile_biped_corridor_and_bench) without measured "
                "robotics bay floor area m2; not imputed."
            ),
            "source_ref": "robots/pocket-pal/profile.json",
        },
        "crew_hours_per_day": {
            "resource": "crew_hours_per_day",
            "direction": "demand",
            "value": _to_float(state["local_crew_hours"]),
            "status": status,
            "basis": crew_basis,
            "source_ref": num_source_ref,
        },
        "robot_hours_per_day": {
            "resource": "robot_hours_per_day",
            "direction": "supply",
            "value": _to_float(state["total_robot_hours"]),
            "status": status,
            "basis": robot_basis,
            "source_ref": num_source_ref,
        },
        "drone_flight_minutes_per_day": {
            "resource": "drone_flight_minutes_per_day",
            "direction": "demand",
            "value": None,
            "status": "not_assessed",
            "basis": (
                "examples/fleet-coverage-check.json audits read-only aggregate synthetic survey "
                "receipts from follow-me-drone-agent and does not schedule or consume daily drone "
                "flight minutes; aerial scheduling remains owned by drone-ops (not imputed)."
            ),
            "source_ref": "examples/fleet-coverage-check.json",
        },
        "oxygen_kg_per_day": {
            "resource": "oxygen_kg_per_day",
            "direction": "demand",
            "value": None,
            "status": "not_assessed",
            "basis": (
                "humanoid-robotics models electromechanical robot concepts only and does not model "
                "crew metabolic or bay oxygen consumption; atmosphere ledgers remain owned by "
                "habitat-resource-sandbox (not imputed)."
            ),
            "source_ref": "docs/architecture.md",
        },
        "consumables_kg_per_day": {
            "resource": "consumables_kg_per_day",
            "direction": "demand",
            "value": None,
            "status": "not_assessed",
            "basis": (
                f"examples/pocket-pal-readiness-check.json records hardware_reference and robot "
                f"spare masses as unmeasured (manufacturing_release=false, "
                f"fabrication_release=false). Recurring wear-part workshop demand "
                f"({spares_wk} fabrication_bay_time h/week at {site_id}) is quantified in "
                f"{DEFAULT_SPARES_LEDGER_RELPATH} in workshop hours and part counts only; daily "
                f"spare mass in kg/day is never imputed."
            ),
            "source_ref": f"examples/pocket-pal-readiness-check.json, {DEFAULT_SPARES_LEDGER_RELPATH}",
        },
        "food_kcal_per_day": {
            "resource": "food_kcal_per_day",
            "direction": "demand",
            "value": None,
            "status": "not_assessed",
            "basis": (
                "humanoid-robotics models robot concepts and inert custody logistics only and "
                "does not model resident caloric food demand; not imputed."
            ),
            "source_ref": "docs/architecture.md",
        },
    }

    resources = []
    for res_name in canonical_resources:
        if res_name not in resource_map:
            raise TaskContractError(f"unhandled canonical scenario resource: {res_name}")
        resources.append(resource_map[res_name])

    return {
        "site_id": site_id,
        "applicability": cfg["applicability"],
        "applicability_note": cfg["applicability_note"],
        "resources": resources,
    }


def _compute_all_site_states(
    *,
    repo_root: Path = DEFAULT_REPO_ROOT,
    scenario_path: Path | None = None,
    registry_path: Path | None = None,
    operating_cycles_path: Path | None = None,
    sweep_report_path: Path | None = None,
    zone_requests: list[dict[str, Any]] | None = None,
) -> tuple[dict[str, Any], str, dict[str, Any], list[dict[str, Any]]]:
    scen_p, reg_p, cyc_p, swp_p = _resolve_v2_input_paths(
        repo_root, scenario_path, registry_path, operating_cycles_path, sweep_report_path
    )
    scenario, scenario_sha = _load_scenario_v2(scen_p)
    scenario_site_ids = set(scenario["sites_by_id"].keys())
    expected_site_ids = set(SITE_FLEET_PROFILES.keys())
    missing_sites = sorted(expected_site_ids - scenario_site_ids)
    extra_sites = sorted(scenario_site_ids - expected_site_ids)
    if missing_sites:
        raise TaskContractError(
            f"settlement-002 scenario missing configured sites: {', '.join(missing_sites)}"
        )
    if extra_sites:
        raise TaskContractError(
            f"settlement-002 scenario declares unconfigured sites: {', '.join(extra_sites)}"
        )

    cap = _extract_capacity(reg_p, cyc_p, swp_p)
    platform_ops_by_zone = _load_platform_ops_by_zone(reg_p)
    valid_zones = set(scenario["zone_map"].keys())

    sorted_site_ids = sorted(scenario["sites_by_id"].keys())
    states = [
        _compute_site_state(
            site_meta=scenario["sites_by_id"][sid],
            horizon_days=scenario["horizon_days"],
            cap=cap,
            platform_ops_by_zone=platform_ops_by_zone,
            valid_zones=valid_zones,
            zone_requests=zone_requests,
        )
        for sid in sorted_site_ids
    ]
    return scenario, scenario_sha, cap, states


def build_fleet_spares_ledger(
    *,
    repo_root: Path = DEFAULT_REPO_ROOT,
    scenario_path: Path | None = None,
    registry_path: Path | None = None,
    operating_cycles_path: Path | None = None,
    sweep_report_path: Path | None = None,
    zone_requests: list[dict[str, Any]] | None = None,
    generated_by: str = DEFAULT_GENERATED_BY_SPARES,
) -> dict[str, Any]:
    """Compute the 7-site robot fleet operations & fabrication-spares request ledger."""
    scenario, scenario_sha, cap, states = _compute_all_site_states(
        repo_root=repo_root,
        scenario_path=scenario_path,
        registry_path=registry_path,
        operating_cycles_path=operating_cycles_path,
        sweep_report_path=sweep_report_path,
        zone_requests=zone_requests,
    )

    part_catalog = [
        {
            "part_category": part["part_category"],
            "title": part["title"],
            "applicable_platforms": list(part["applicable_platforms"]),
            "base_rate_per_100_robot_hours": _to_float(part["base_rate_per_100_robot_hours"]),
            "fabrication_bay_hours_per_part": _to_float(part["fabrication_bay_hours_per_part"]),
            "workshop_processes": list(part["workshop_processes"]),
            "mass_kg": None,
            "mass_status": "not_assessed",
            "status": "declared_assumption",
            "description": part["description"],
        }
        for part in WEAR_PART_CATALOG
    ]

    site_ledgers: list[dict[str, Any]] = []
    summary_by_site: list[dict[str, Any]] = []
    for state in states:
        meta = state["site_meta"]
        cfg = state["cfg"]
        spares_totals = state["spares_totals"]
        site_ledgers.append(
            {
                "site_id": meta["site_id"],
                "site_title": meta["title"],
                "site_tier": meta["tier"],
                "gravity_g": meta["gravity_g"],
                "atmosphere_mode": meta["atmosphere_mode"],
                "resupply_mode": meta["resupply_mode"],
                "applicability": cfg["applicability"],
                "applicability_note": cfg["applicability_note"],
                "fleet_operations": {
                    "resource_status": cfg["resource_status"],
                    "totals": {
                        "robot_hours_per_day": _to_float(state["total_robot_hours"]),
                        "robot_hours_per_week": _to_float(state["total_robot_hours_week"]),
                        "electricity_kwh_per_day": _to_float(state["total_elec"]),
                        "local_crew_hours_per_day": _to_float(state["local_crew_hours"]),
                        "remote_supervision_hours_per_day": _to_float(
                            state["remote_supervision_hours"]
                        ),
                    },
                    "allocation_policy": (
                        "priority_then_zone_id; zone_specialized_platforms_before_general_platforms; "
                        "strict_registry_domain_eligibility"
                    ),
                    "zone_allocation": state["allocation"],
                },
                "spares_requests": state["spares_rows"],
                "site_spares_totals": spares_totals,
            }
        )
        summary_by_site.append(
            {
                "site_id": meta["site_id"],
                "site_tier": meta["tier"],
                "applicability": cfg["applicability"],
                "robot_hours_per_day": _to_float(state["total_robot_hours"]),
                "electricity_kwh_per_day": _to_float(state["total_elec"]),
                "local_crew_hours_per_day": _to_float(state["local_crew_hours"]),
                "remote_supervision_hours_per_day": _to_float(state["remote_supervision_hours"]),
                "expected_parts_per_week": spares_totals["expected_parts_per_week"],
                "fabrication_bay_hours_per_week": spares_totals["fabrication_bay_hours_per_week"],
                "fabrication_bay_hours_per_horizon": spares_totals[
                    "fabrication_bay_hours_per_horizon"
                ],
                "dominant_part_category": spares_totals["dominant_part_category"],
            }
        )

    peak_site = max(
        states,
        key=lambda st: (
            st["spares_totals_dec"]["fabrication_bay_hours_per_week"],
            st["site_meta"]["site_id"],
        ),
    )
    min_site = min(
        states,
        key=lambda st: (
            st["spares_totals_dec"]["fabrication_bay_hours_per_week"],
            st["site_meta"]["site_id"],
        ),
    )

    document = {
        "schema": SPARES_LEDGER_SCHEMA,
        "scenario_id": scenario["scenario_id"],
        "scenario_sha256": scenario_sha,
        "horizon_days": scenario["horizon_days"],
        "repo": REPO_NAME,
        "zone_id": ZONE_ID,
        "target_repo": TARGET_SPARES_REPO,
        "target_zone": TARGET_SPARES_ZONE,
        "service_id": TARGET_SPARES_SERVICE,
        "generated_by": _text(generated_by, "generated_by"),
        "part_catalog": part_catalog,
        "site_ledgers": site_ledgers,
        "cross_site_summary": {
            "site_count": len(site_ledgers),
            "comparison_basis": (
                "Comparative alternative sites are reported individually per site and are not "
                "summed as concurrent multi-planet deployments."
            ),
            "peak_fabrication_bay_site": peak_site["site_meta"]["site_id"],
            "peak_fabrication_bay_hours_per_week": peak_site["spares_totals"][
                "fabrication_bay_hours_per_week"
            ],
            "min_fabrication_bay_site": min_site["site_meta"]["site_id"],
            "min_fabrication_bay_hours_per_week": min_site["spares_totals"][
                "fabrication_bay_hours_per_week"
            ],
            "by_site": summary_by_site,
        },
        "source_digests": {
            "scenario_sha256": scenario_sha,
            "registry_sha256": cap["digests"]["registry_sha256"],
            "operating_cycles_sha256": cap["digests"]["operating_cycles_sha256"],
            "sweep_report_sha256": cap["digests"]["sweep_report_sha256"],
        },
        "boundaries": {
            "synthetic": True,
            "scope": "simulation_only",
            "simulation_only": True,
            "physical_operation_authorized": False,
            "fabrication_release": False,
            "eligible_for_fabrication": False,
            "manufacturing_release": False,
            "hardware_readiness_claimed": False,
            "consumable_mass_kg_imputed": False,
            "human_review_required": True,
            "gates_unresolved": True,
            "unresolved_gate_ids": list(CANONICAL_GATE_IDS),
            "sustainability": "not_assessed",
        },
        "notice": SPARES_LEDGER_NOTICE,
    }
    _check_no_forbidden_flags(document, "fabrication-spares ledger")
    return document


def allocate_multisite_robot_labor(
    *,
    repo_root: Path = DEFAULT_REPO_ROOT,
    scenario_path: Path | None = None,
    registry_path: Path | None = None,
    operating_cycles_path: Path | None = None,
    sweep_report_path: Path | None = None,
    zone_requests: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Allocate available robot_hours_per_day across requesting zones for all 7 settlement-002 sites."""
    scenario, scenario_sha, cap, states = _compute_all_site_states(
        repo_root=repo_root,
        scenario_path=scenario_path,
        registry_path=registry_path,
        operating_cycles_path=operating_cycles_path,
        sweep_report_path=sweep_report_path,
        zone_requests=zone_requests,
    )
    sites_alloc = [
        {
            "site_id": st["site_meta"]["site_id"],
            "site_tier": st["site_meta"]["tier"],
            "applicability": st["cfg"]["applicability"],
            "resource_status": st["cfg"]["resource_status"],
            "local_crew_hours_per_day": _to_float(st["local_crew_hours"]),
            "remote_supervision_hours_per_day": _to_float(st["remote_supervision_hours"]),
            "allocation": st["allocation"],
        }
        for st in states
    ]
    return {
        "schema": MULTISITE_ALLOCATION_SCHEMA,
        "scenario_id": scenario["scenario_id"],
        "scenario_sha256": scenario_sha,
        "repo": REPO_NAME,
        "zone_id": ZONE_ID,
        "service_id": "robot_labor",
        "request_source": "inline_requests" if zone_requests is not None else "site_registry_baseline",
        "site_count": len(sites_alloc),
        "sites": sites_alloc,
        "source_digests": {
            "scenario_sha256": scenario_sha,
            "registry_sha256": cap["digests"]["registry_sha256"],
            "operating_cycles_sha256": cap["digests"]["operating_cycles_sha256"],
            "sweep_report_sha256": cap["digests"]["sweep_report_sha256"],
        },
        "boundaries": {
            "synthetic": True,
            "scope": "simulation_only",
            "simulation_only": True,
            "physical_operation_authorized": False,
            "fabrication_release": False,
            "eligible_for_fabrication": False,
            "manufacturing_release": False,
            "hardware_readiness_claimed": False,
            "human_review_required": True,
            "gates_unresolved": True,
            "unresolved_gate_ids": list(CANONICAL_GATE_IDS),
            "sustainability": "not_assessed",
        },
    }


def build_settlement_multisite_contribution(
    *,
    repo_root: Path = DEFAULT_REPO_ROOT,
    scenario_path: Path | None = None,
    registry_path: Path | None = None,
    operating_cycles_path: Path | None = None,
    sweep_report_path: Path | None = None,
    generated_by: str = DEFAULT_GENERATED_BY_V2,
) -> dict[str, Any]:
    """Derive ``humanoid-robotics`` ``settlement-contribution/2`` JSON across all 7 sites."""
    scenario, scenario_sha, cap, states = _compute_all_site_states(
        repo_root=repo_root,
        scenario_path=scenario_path,
        registry_path=registry_path,
        operating_cycles_path=operating_cycles_path,
        sweep_report_path=sweep_report_path,
    )

    canonical_resources = scenario["resources"]
    site_profiles = [
        _build_site_profile_v2(state, cap, canonical_resources) for state in states
    ]
    site_profiles.sort(key=lambda sp: sp["site_id"])

    by_site_id = {st["site_meta"]["site_id"]: st for st in states}
    earth = by_site_id["earth-subsurface"]
    underwater = by_site_id["earth-underwater"]
    mars = by_site_id["mars-subsurface"]
    moon = by_site_id["moon-subsurface"]
    orbital = by_site_id["orbital-station"]
    sat = by_site_id["satellite-platform"]
    sky = by_site_id["sky-island"]
    peak_spares = max(
        states,
        key=lambda st: (
            st["spares_totals_dec"]["fabrication_bay_hours_per_week"],
            st["site_meta"]["site_id"],
        ),
    )
    min_spares = min(
        states,
        key=lambda st: (
            st["spares_totals_dec"]["fabrication_bay_hours_per_week"],
            st["site_meta"]["site_id"],
        ),
    )

    services = [
        {
            "service_id": "robot_labor",
            "direction": "provides",
            "counterpart_zone": None,
            "status": "derived",
            "description": (
                f"Supervised simulation-only multi-site robot labor capacity spanning all 7 "
                f"settlement-002 sites: {_fmt_dec(earth['total_robot_hours'])} h/day on "
                f"earth-subsurface (derived), {_fmt_dec(mars['total_robot_hours'])} h/day on "
                f"mars-subsurface and {_fmt_dec(moon['total_robot_hours'])} h/day on "
                f"moon-subsurface (dust-seal derated), {_fmt_dec(underwater['total_robot_hours'])} "
                f"h/day indoor Pocket Pal on earth-underwater and "
                f"{_fmt_dec(sky['total_robot_hours'])} h/day on sky-island, "
                f"{_fmt_dec(orbital['total_robot_hours'])} h/day anchored microgravity "
                f"manipulation on orbital-station, and {_fmt_dec(sat['total_robot_hours'])} "
                f"h/day periodic tethered teleop servicing on satellite-platform; "
                f"simulation-only, no physical operation or hardware readiness claimed."
            ),
        },
        {
            "service_id": "power_and_water_utilities",
            "direction": "needs",
            "counterpart_zone": "life-support",
            "status": "derived",
            "description": (
                f"Needs shared electrical bus charging supply across all 7 sites "
                f"({_fmt_dec(earth['total_elec'])} kWh/day on earth-subsurface, "
                f"{_fmt_dec(mars['total_elec'])} kWh/day on mars-subsurface, "
                f"{_fmt_dec(moon['total_elec'])} kWh/day on moon-subsurface, "
                f"{_fmt_dec(underwater['total_elec'])} kWh/day indoor Pocket Pal on "
                f"earth-underwater and {_fmt_dec(sky['total_elec'])} kWh/day on sky-island, "
                f"{_fmt_dec(orbital['total_elec'])} kWh/day on orbital-station, and "
                f"{_fmt_dec(sat['total_elec'])} kWh/day on satellite-platform) coordinated "
                f"with habitat shared-bus reserve-margin profiles; robotics bay water demand "
                f"remains not_assessed."
            ),
        },
        {
            "service_id": "fabrication_bay_time",
            "direction": "needs",
            "counterpart_zone": "fabrication-yard",
            "status": "derived",
            "description": (
                f"Needs shared workshop machining and part fabrication capacity directed to "
                f"open-construction-equipment for recurring wear-part categories "
                f"(actuator_brackets, cable_guides, dust_seals, gripper_pads) quantified in "
                f"{DEFAULT_SPARES_LEDGER_RELPATH}: "
                f"{_fmt_dec(min_spares['spares_totals_dec']['fabrication_bay_hours_per_week'])} "
                f"h/week ({min_spares['site_meta']['site_id']}) to "
                f"{_fmt_dec(peak_spares['spares_totals_dec']['fabrication_bay_hours_per_week'])} "
                f"h/week ({peak_spares['site_meta']['site_id']}, dust_seals driven), with "
                f"{_fmt_dec(earth['spares_totals_dec']['fabrication_bay_hours_per_week'])} "
                f"h/week on earth-subsurface. Stage 3 fabrication remains blocked "
                f"(fabrication_release=false, eligible_for_fabrication=false, "
                f"manufacturing_release=false, simulation_only=true)."
            ),
        },
        {
            "service_id": "equipment_maintenance",
            "direction": "needs",
            "counterpart_zone": "fabrication-yard",
            "status": "planned",
            "description": (
                "Needs mechanical, electrical, actuator, dust-seal, and powertrain inspection "
                "and repair support for Pocket Pal and BF-001 concept platforms across surface "
                "and orbital sites once subsystem bench qualification exists."
            ),
        },
        {
            "service_id": "crew_training",
            "direction": "needs",
            "counterpart_zone": "training-center",
            "status": "derived",
            "description": (
                "Needs operator supervision, dust-seal inspection, and microgravity teleoperation "
                "scheduling exercises grounded in examples/course-scheduling-fixture.json and "
                "the uniStem humanoid-workspace lab schedule (link-only boundary preserved)."
            ),
        },
    ]

    dependencies = [
        {
            "on_repo": "habitat-resource-sandbox",
            "reason": "7-site settlement-002 comparative contract, shared electrical bus power supply, reserve-margin profiles, and habitat maintenance concept linkage.",
        },
        {
            "on_repo": "open-construction-equipment",
            "reason": "BUNKER-01 robot interface register (RI-015/019/020), work breakdown (BW-015/019/020), BG-001..015 gates, BF-001 recurring operating cycles, and fabrication_bay_time spares workshop support.",
        },
        {
            "on_repo": "rural-florida-agriculture",
            "reason": "Farm dry-yard task schedule (yard-schedule-example.json) and midday solar surplus charging windows for Pocket Pal and BF-001 rehearsals.",
        },
        {
            "on_repo": "uniStemCourseSimulators",
            "reason": "Shared-workspace operator training exercises and formative scheduling lab (humanoid-workspace.csv; link-only boundary preserved).",
        },
        {
            "on_repo": "bioprinting-workbench",
            "reason": "Inert lab-bench custody receipt and hash-linked custody-chain schemas accepted by audit-custody.",
        },
        {
            "on_repo": "organoid-phenotyping",
            "reason": "Development-only inert size-interval handoff receipt schema accepted by audit-custody.",
        },
        {
            "on_repo": "machine-cad-agent",
            "reason": "Pocket Pal CAD geometry, unmeasured hardware reference, and inert-transfer variant/sweep fixtures (CAD ownership stays upstream).",
        },
    ]

    gates = [
        "BG-001..015 remain UNRESOLVED (human authority required; construction_authorized=false, physical_operation_authorized=false).",
        "Sustainability remains not_assessed across all 7 modeled sites and robotics bay operations.",
        "Pocket Pal remains at digital_concept stage with checked_poses == 0, manufacturing_release=false, fabrication_release=false, eligible_for_fabrication=false, and all Stage 1-4 readiness gates blocked.",
        "All 14 operations in examples/robot-operations-registry.json keep simulation_only=true, physical_operation_authorized=false, and human_review_required=true; no autonomous or physical robot operation is claimed or authorized.",
        "Integrated deep-space-ship remains deferred pending the five physical ledgers recorded in examples/spaceship-concept-boundary.json.",
        "Owner review and approval of synthetic settlement-002 7-site contribution and fabrication-spares request ledger pending (agent-run personal hobby/learning prototype).",
    ]

    contribution = {
        "schema": CONTRIBUTION_V2_SCHEMA,
        "scenario_id": scenario["scenario_id"],
        "scenario_sha256": scenario_sha,
        "repo": REPO_NAME,
        "zone_id": ZONE_ID,
        "synthetic": True,
        "site_profiles": site_profiles,
        "services": services,
        "dependencies": dependencies,
        "gates": gates,
        "generated_by": _text(generated_by, "generated_by"),
    }
    _check_no_forbidden_flags(contribution, "settlement-002 contribution")
    return contribution


__all__ = [
    "CONTRIBUTION_V2_SCHEMA",
    "DEFAULT_CONTRIBUTION_V2_RELPATH",
    "DEFAULT_GENERATED_BY_SPARES",
    "DEFAULT_GENERATED_BY_V2",
    "DEFAULT_SCENARIO_V2_RELPATH",
    "DEFAULT_SPARES_LEDGER_RELPATH",
    "EXPECTED_SCENARIO_V2_ID",
    "MULTISITE_ALLOCATION_SCHEMA",
    "PINNED_SCENARIO_V2_BYTES",
    "PINNED_SCENARIO_V2_SHA256",
    "SCENARIO_V2_SCHEMA",
    "SITE_FLEET_PROFILES",
    "SPARES_LEDGER_SCHEMA",
    "WEAR_PART_CATALOG",
    "allocate_multisite_robot_labor",
    "build_fleet_spares_ledger",
    "build_settlement_multisite_contribution",
    "canonical_json_bytes",
    "check_safe_output_path",
    "sha256_bytes",
    "write_canonical_json",
]
