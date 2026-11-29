"""Audit research-side provenance receipts strictly as inert logistics records."""

from __future__ import annotations

import hashlib
from pathlib import Path

from .task import (
    SHA256_RE,
    TaskContractError,
    _list,
    _object,
    _text,
)

AUDIT_SCHEMA = "humanoid-robotics/custody-audit/1"

SUPPORTED_RECEIPT_SCHEMAS = (
    "bioprinting-workbench/inert-custody-receipt/1",
    "baseevidence-desk-receipt/1",
    "iris-color-without-contacts/desk-receipt/1",
    "organoid-size-interval-handoff/1",
)

# Any nested or top-level boolean True on these keys fails closed immediately.
FORBIDDEN_TRUE_FLAGS = (
    "biologicalMaterialPresent",
    "robotActuationAuthorized",
    "human_intervention_authorized",
    "clinicalOrSurgicalRelease",
    "biological_claim_allowed",
    "confirmatory_claim_allowed",
    "manufacturing_release",
    "physical_operation_authorized",
    "guide_design_provided",
    "guide_design_or_protocol_provided",
    "personal_genome_accepted",
    "clinical_or_agronomic_efficacy_established",
    "human_benefit_or_rejuvenation_assessed",
)


def _scan_forbidden_flags(node, path="$", hits=None):
    if hits is None:
        hits = []
    if isinstance(node, dict):
        for key, value in node.items():
            child_path = f"{path}.{key}"
            if key in FORBIDDEN_TRUE_FLAGS and value is True:
                hits.append(f"forbidden_true_flag:{child_path}")
            _scan_forbidden_flags(value, child_path, hits)
    elif isinstance(node, list):
        for idx, item in enumerate(node):
            _scan_forbidden_flags(item, f"{path}[{idx}]", hits)
    return hits


def _require_sha256_str(value, label, blockers):
    if not isinstance(value, str) or not SHA256_RE.fullmatch(value):
        blockers.append(f"invalid_sha256:{label}")
        return None
    return value


def _audit_bioprinting_receipt(doc):
    blockers = []
    if doc.get("carrierClass") != "inert_simulation_record":
        blockers.append("bioprinting:carrierClass_not_inert_simulation_record")
    if doc.get("biologicalMaterialPresent") is not False:
        blockers.append("bioprinting:biologicalMaterialPresent_must_be_false")
    if doc.get("robotActuationAuthorized") is not False:
        blockers.append("bioprinting:robotActuationAuthorized_must_be_false")
    if doc.get("clinicalOrSurgicalRelease") is not False:
        blockers.append("bioprinting:clinicalOrSurgicalRelease_must_be_false")
    if doc.get("humanReviewRequired") is not True:
        blockers.append("bioprinting:humanReviewRequired_must_be_true")
    artifact_sha = _require_sha256_str(doc.get("artifactSha256"), "artifactSha256", blockers)
    artifact_bytes = doc.get("artifactBytes")
    if isinstance(artifact_bytes, bool) or not isinstance(artifact_bytes, int) or artifact_bytes <= 0:
        blockers.append("bioprinting:artifactBytes_must_be_positive_int")
    checkpoints = doc.get("custodyCheckpoints")
    if not isinstance(checkpoints, dict):
        blockers.append("bioprinting:custodyCheckpoints_missing")
        producer = handoff_id = None
    else:
        producer = checkpoints.get("producer")
        handoff_id = checkpoints.get("handoffId")
        if not isinstance(producer, str) or not producer.strip():
            blockers.append("bioprinting:custodyCheckpoints.producer_missing")
        if not isinstance(handoff_id, str) or not handoff_id.strip():
            blockers.append("bioprinting:custodyCheckpoints.handoffId_missing")
        if checkpoints.get("verificationMethod") != "sha256":
            blockers.append("bioprinting:verificationMethod_must_be_sha256")
    return {
        "source_project": "bioprinting-workbench",
        "carrier_class": doc.get("carrierClass"),
        "handoff_id": handoff_id,
        "producer": producer,
        "pinned_digests": {"artifactSha256": artifact_sha},
        "human_review_required": doc.get("humanReviewRequired") is True,
    }, blockers


def _audit_baseevidence_receipt(doc):
    blockers = []
    inputs = doc.get("inputs")
    pinned = {}
    if not isinstance(inputs, dict):
        blockers.append("baseevidence:inputs_missing")
    else:
        for key in ("outcomes_sha256", "studies_sha256"):
            pinned[key] = _require_sha256_str(inputs.get(key), f"inputs.{key}", blockers)
        if "plant_addendum_sha256" in inputs and inputs["plant_addendum_sha256"] is not None:
            pinned["plant_addendum_sha256"] = _require_sha256_str(
                inputs.get("plant_addendum_sha256"), "inputs.plant_addendum_sha256", blockers
            )
    rollup_pin = doc.get("rollup_pin")
    if isinstance(rollup_pin, dict):
        pinned["domain_rollup_sha256"] = _require_sha256_str(
            rollup_pin.get("domain_rollup_sha256"), "rollup_pin.domain_rollup_sha256", blockers
        )
    else:
        blockers.append("baseevidence:rollup_pin_missing")

    boundaries = doc.get("epistemic_boundaries")
    if not isinstance(boundaries, dict):
        blockers.append("baseevidence:epistemic_boundaries_missing")
    else:
        for flag in (
            "personal_genome_accepted",
            "guide_design_provided",
            "clinical_or_agronomic_efficacy_established",
            "human_benefit_or_rejuvenation_assessed",
        ):
            if boundaries.get(flag) is not False:
                blockers.append(f"baseevidence:{flag}_must_be_false")
        if boundaries.get("scientific_review") != "not_established_by_this_tool":
            blockers.append("baseevidence:scientific_review_boundary_missing")

    plant_addendum = doc.get("plant_addendum")
    if isinstance(plant_addendum, dict):
        if plant_addendum.get("substitutes_for_environmental_control") is not False:
            blockers.append("baseevidence:plant_addendum_env_control_boundary_missing")
        if plant_addendum.get("guide_design_or_protocol_provided") is not False:
            blockers.append("baseevidence:plant_addendum_protocol_boundary_missing")

    return {
        "source_project": "base-editing-evidence",
        "carrier_class": "inert_evidence_inventory_receipt",
        "handoff_id": None,
        "producer": "base-editing-evidence",
        "pinned_digests": pinned,
        "human_review_required": True,
    }, blockers


def _audit_iris_receipt(doc):
    blockers = []
    if doc.get("synthetic_only") is not True:
        blockers.append("iris:synthetic_only_must_be_true")
    if doc.get("human_intervention_authorized") is not False:
        blockers.append("iris:human_intervention_authorized_must_be_false")
    if doc.get("isotope_readout_mandatory") is not True:
        blockers.append("iris:isotope_readout_mandatory_must_be_true")
    if doc.get("owner_wet_lab_gates_pending") is not True:
        blockers.append("iris:owner_wet_lab_gates_pending_must_be_true")
    if doc.get("robot_custody_scope") != "evidence_and_inert_barcode_logistics_only":
        blockers.append("iris:robot_custody_scope_invalid")

    guardrails = doc.get("guardrails")
    if not isinstance(guardrails, dict):
        blockers.append("iris:guardrails_missing")
    else:
        if guardrails.get("human_intervention_authorized") is not False:
            blockers.append("iris:guardrails.human_intervention_authorized_must_be_false")
        if guardrails.get("isotope_readout_mandatory") is not True:
            blockers.append("iris:guardrails.isotope_readout_mandatory_must_be_true")
        if guardrails.get("pooled_statistics_reported") is not False:
            blockers.append("iris:guardrails.pooled_statistics_must_be_false")
        if guardrails.get("wilson_intervals_reported") is not False:
            blockers.append("iris:guardrails.wilson_intervals_must_be_false")

    counts = doc.get("descriptive_per_scenario_counts")
    if not isinstance(counts, dict):
        blockers.append("iris:descriptive_per_scenario_counts_missing")
    else:
        if counts.get("pooled_statistics_reported") is not False:
            blockers.append("iris:pooled_statistics_reported_must_be_false")
        if counts.get("wilson_intervals_reported") is not False:
            blockers.append("iris:wilson_intervals_reported_must_be_false")

    pinned = {}
    for key in ("evidence_gap_matrix_sha256", "strata_fixture_sha256", "paired_washout_receipt_sha256"):
        pinned[key] = _require_sha256_str(doc.get(key), key, blockers)

    return {
        "source_project": "iris-color-without-contacts",
        "carrier_class": "evidence_and_inert_barcode_logistics_only",
        "handoff_id": None,
        "producer": doc.get("project", "iris-color-without-contacts"),
        "pinned_digests": pinned,
        "human_review_required": True,
    }, blockers


def _audit_organoid_size_handoff(doc):
    blockers = []
    if doc.get("development_only") is not True:
        blockers.append("organoid:development_only_must_be_true")
    if doc.get("held_out_groups_excluded") is not True:
        blockers.append("organoid:held_out_groups_excluded_must_be_true")
    if doc.get("confirmatory_claim_allowed") is not False:
        blockers.append("organoid:confirmatory_claim_allowed_must_be_false")
    if doc.get("biological_claim_allowed") is not False:
        blockers.append("organoid:biological_claim_allowed_must_be_false")

    pinned = {}
    for key in ("source_receipt_sha256", "measurements_sha256", "study_plan_sha256"):
        pinned[key] = _require_sha256_str(doc.get(key), key, blockers)
    if doc.get("objects_sha256") is not None:
        pinned["objects_sha256"] = _require_sha256_str(doc.get("objects_sha256"), "objects_sha256", blockers)

    scale = doc.get("um_per_px")
    if isinstance(scale, bool) or not isinstance(scale, (int, float)) or scale <= 0:
        blockers.append("organoid:um_per_px_invalid")
    provenance = doc.get("scale_provenance")
    if not isinstance(provenance, str) or not provenance.strip():
        blockers.append("organoid:scale_provenance_missing")

    producer_obj = doc.get("producer")
    producer_name = producer_obj.get("tool") if isinstance(producer_obj, dict) else None
    return {
        "source_project": "organoid-phenotyping",
        "carrier_class": "inert_development_size_handoff_receipt",
        "handoff_id": None,
        "producer": producer_name or "organoid-phenotyping",
        "pinned_digests": pinned,
        "human_review_required": True,
    }, blockers


def audit_custody(document, *, source_path: str | Path | None = None):
    """Validate a research-side provenance receipt strictly as an inert logistics record."""
    document = _object(document, "custody receipt")
    receipt_schema = _text(document.get("schema"), "schema")
    if receipt_schema not in SUPPORTED_RECEIPT_SCHEMAS:
        raise TaskContractError(
            f"unsupported custody receipt schema {receipt_schema!r}; expected one of {', '.join(SUPPORTED_RECEIPT_SCHEMAS)}"
        )

    blockers = _scan_forbidden_flags(document)
    if receipt_schema == "bioprinting-workbench/inert-custody-receipt/1":
        meta, schema_blockers = _audit_bioprinting_receipt(document)
    elif receipt_schema == "baseevidence-desk-receipt/1":
        meta, schema_blockers = _audit_baseevidence_receipt(document)
    elif receipt_schema == "iris-color-without-contacts/desk-receipt/1":
        meta, schema_blockers = _audit_iris_receipt(document)
    else:
        meta, schema_blockers = _audit_organoid_size_handoff(document)

    blockers.extend(schema_blockers)
    # Deduplicate while preserving deterministic order.
    deduped = list(dict.fromkeys(blockers))

    source_sha256 = None
    if source_path is not None:
        path = Path(source_path)
        if path.is_file():
            source_sha256 = hashlib.sha256(path.read_bytes()).hexdigest()

    return {
        "schema": AUDIT_SCHEMA,
        "receipt_schema": receipt_schema,
        "source_project": meta["source_project"],
        "source_receipt_sha256": source_sha256,
        "custody_scope": "inert_receipt_and_barcode_logistics_only",
        "carrier_class": meta["carrier_class"],
        "producer": meta["producer"],
        "handoff_id": meta["handoff_id"],
        "pinned_digests": meta["pinned_digests"],
        "human_review_required": meta["human_review_required"],
        "status": "eligible_inert_custody_receipt" if not deduped else "blocked",
        "blockers": deduped,
        "biological_claim_allowed": False,
        "biological_material_present": False,
        "clinical_or_surgical_release": False,
        "human_intervention_authorized": False,
        "manufacturing_release": False,
        "physical_operation_authorized": False,
    }
