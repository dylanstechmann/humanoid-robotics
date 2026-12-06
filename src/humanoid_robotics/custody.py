"""Audit research-side provenance receipts strictly as inert logistics records."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
import re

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
    "bioprinting-workbench/custody-chain/1",
    "baseevidence-desk-receipt/1",
    "base-editing-hub/desk-receipt/2",
    "iris-color-without-contacts/desk-receipt/1",
    "reversible-iris-color-change/desk-receipt/2",
    "organoid-size-interval-handoff/1",
    "synthetic-aerial-review-decision/1",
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

CUSTODY_CHAIN_SCHEMA = "bioprinting-workbench/custody-chain/1"
CUSTODY_CHAIN_KEYS = frozenset((
    "schema",
    "canonicalization",
    "carrierClass",
    "biologicalMaterialPresent",
    "robotActuationAuthorized",
    "clinicalOrSurgicalRelease",
    "humanReviewRequired",
    "verificationMethod",
    "linkCount",
    "chainHeadSha256",
    "links",
))
CUSTODY_CHAIN_LINK_KEYS = frozenset((
    "position",
    "receiptSha256",
    "producer",
    "handoffId",
    "previous_link_sha256",
))
CUSTODY_CHAIN_CANONICALIZATION = "sorted-json-lf/1"
CUSTODY_CHAIN_MIN_LINKS = 2
CUSTODY_CHAIN_MAX_PRODUCER_LEN = 128
CUSTODY_CHAIN_HANDOFF_ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._:-]{1,95}$")

AERIAL_DECISION_SCHEMA = "synthetic-aerial-review-decision/1"
AERIAL_DECISION_KEYS = frozenset((
    "schema",
    "job_id",
    "scenario_id",
    "queue_sha256",
    "decision",
    "as_of_minute",
    "reviewer",
    "evidence_recorded",
    "status",
    "in_review_queue",
    "human_review_still_required",
    "physical_operation_authorized",
    "resolves_human_gate",
    "synthetic",
    "notice",
))
AERIAL_DECISIONS = ("acknowledged_in_simulation", "deferred")
AERIAL_REVIEWER = "synthetic_simulation_only"
AERIAL_CONFIRMED_STATUSES = ("confirmed_on_time", "confirmed_late")
AERIAL_UNCONFIRMED_STATUS = "unconfirmed"
AERIAL_MISSING_STATUSES = ("no_record", "not_ready", "pending", "overdue")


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


def _canonical_sorted_json_lf(value):
    """Canonical compact sorted-key JSON with one trailing LF (sorted-json-lf/1)."""
    return json.dumps(
        value, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False
    ) + "\n"


def _link_sha256(link):
    return hashlib.sha256(_canonical_sorted_json_lf(link).encode("utf-8")).hexdigest()


def _audit_bioprinting_chain(doc):
    blockers = []
    if set(doc) != CUSTODY_CHAIN_KEYS:
        missing = sorted(CUSTODY_CHAIN_KEYS - set(doc))
        extra = sorted(set(doc) - CUSTODY_CHAIN_KEYS)
        if missing:
            blockers.append("custody_chain:missing_keys:" + ",".join(missing))
        if extra:
            blockers.append("custody_chain:unexpected_keys:" + ",".join(extra))
    if doc.get("canonicalization") != CUSTODY_CHAIN_CANONICALIZATION:
        blockers.append("custody_chain:canonicalization_must_be_sorted_json_lf")
    if doc.get("carrierClass") != "inert_simulation_record":
        blockers.append("custody_chain:carrierClass_not_inert_simulation_record")
    if doc.get("biologicalMaterialPresent") is not False:
        blockers.append("custody_chain:biologicalMaterialPresent_must_be_false")
    if doc.get("robotActuationAuthorized") is not False:
        blockers.append("custody_chain:robotActuationAuthorized_must_be_false")
    if doc.get("clinicalOrSurgicalRelease") is not False:
        blockers.append("custody_chain:clinicalOrSurgicalRelease_must_be_false")
    if doc.get("humanReviewRequired") is not True:
        blockers.append("custody_chain:humanReviewRequired_must_be_true")
    if doc.get("verificationMethod") != "sha256":
        blockers.append("custody_chain:verificationMethod_must_be_sha256")
    chain_head = _require_sha256_str(doc.get("chainHeadSha256"), "chainHeadSha256", blockers)

    links = doc.get("links")
    links_ok = False
    if not isinstance(links, list):
        blockers.append("custody_chain:links_missing")
    elif len(links) < CUSTODY_CHAIN_MIN_LINKS:
        blockers.append("custody_chain:links_below_minimum")
    else:
        links_ok = True

    receipts = {}
    if links_ok:
        link_count = doc.get("linkCount")
        if isinstance(link_count, bool) or not isinstance(link_count, int):
            blockers.append("custody_chain:linkCount_invalid")
        elif link_count != len(links):
            blockers.append("custody_chain:linkCount_mismatch")
        seen = set()
        validated = []
        for index, raw_link in enumerate(links):
            if not isinstance(raw_link, dict):
                blockers.append(f"custody_chain:links[{index}]_not_object")
                links_ok = False
                break
            if set(raw_link) != CUSTODY_CHAIN_LINK_KEYS:
                blockers.append(f"custody_chain:links[{index}]_keys_invalid")
                links_ok = False
                break
            position = raw_link.get("position")
            if isinstance(position, bool) or not isinstance(position, int) or position != index:
                blockers.append(f"custody_chain:links[{index}]_position_invalid")
                links_ok = False
                break
            receipt_sha = _require_sha256_str(
                raw_link.get("receiptSha256"), f"links[{index}].receiptSha256", blockers
            )
            producer = raw_link.get("producer")
            if (not isinstance(producer, str) or not producer.strip()
                    or len(producer) > CUSTODY_CHAIN_MAX_PRODUCER_LEN):
                blockers.append(f"custody_chain:links[{index}]_producer_invalid")
                links_ok = False
                break
            handoff_id = raw_link.get("handoffId")
            if not isinstance(handoff_id, str) or not CUSTODY_CHAIN_HANDOFF_ID_RE.fullmatch(handoff_id):
                blockers.append(f"custody_chain:links[{index}]_handoffId_invalid")
                links_ok = False
                break
            if handoff_id in seen:
                blockers.append(f"custody_chain:links[{index}]_handoffId_duplicate")
                links_ok = False
                break
            seen.add(handoff_id)
            previous = raw_link.get("previous_link_sha256")
            if index == 0:
                if previous is not None:
                    blockers.append("custody_chain:links[0]_previous_link_sha256_must_be_null")
                    links_ok = False
                    break
            else:
                previous = _require_sha256_str(
                    previous, f"links[{index}].previous_link_sha256", blockers
                )
                if previous is None:
                    links_ok = False
                    break
            validated.append(raw_link)
            if receipt_sha is not None:
                receipts[handoff_id] = receipt_sha
        if links_ok:
            previous_sha = None
            for index, raw_link in enumerate(validated):
                computed = _link_sha256(raw_link)
                if raw_link["previous_link_sha256"] != previous_sha:
                    blockers.append(f"custody_chain:links[{index}]_link_break")
                previous_sha = computed
            if chain_head is not None and chain_head != previous_sha:
                blockers.append("custody_chain:chain_head_mismatch")

    pinned = {"chain_head_sha256": chain_head}
    if receipts:
        pinned["receipt_sha256"] = receipts
    return {
        "source_project": "bioprinting-workbench",
        "carrier_class": "inert_hash_linked_custody_chain",
        "handoff_id": None,
        "producer": "bioprinting-workbench",
        "pinned_digests": pinned,
        "human_review_required": doc.get("humanReviewRequired") is True,
    }, blockers


def _audit_aerial_review_decision(doc):
    blockers = []
    if set(doc) != AERIAL_DECISION_KEYS:
        missing = sorted(AERIAL_DECISION_KEYS - set(doc))
        extra = sorted(set(doc) - AERIAL_DECISION_KEYS)
        if missing:
            blockers.append("aerial:missing_keys:" + ",".join(missing))
        if extra:
            blockers.append("aerial:unexpected_keys:" + ",".join(extra))
    job_id = doc.get("job_id")
    if not isinstance(job_id, str) or not job_id.strip():
        blockers.append("aerial:job_id_missing")
    scenario_id = doc.get("scenario_id")
    if not isinstance(scenario_id, str) or not scenario_id.strip():
        blockers.append("aerial:scenario_id_missing")
    queue_sha = _require_sha256_str(doc.get("queue_sha256"), "queue_sha256", blockers)
    if doc.get("decision") not in AERIAL_DECISIONS:
        blockers.append("aerial:decision_not_recognized")
    as_of = doc.get("as_of_minute")
    if isinstance(as_of, bool) or not isinstance(as_of, int) or as_of < 0:
        blockers.append("aerial:as_of_minute_invalid")
    if doc.get("reviewer") != AERIAL_REVIEWER:
        blockers.append("aerial:reviewer_must_be_synthetic_simulation_only")
    status = doc.get("status")
    if not isinstance(status, str) or not status.strip():
        blockers.append("aerial:status_missing")
    if not isinstance(doc.get("in_review_queue"), bool):
        blockers.append("aerial:in_review_queue_must_be_boolean")
    evidence = doc.get("evidence_recorded")
    if evidence is None:
        if status not in AERIAL_MISSING_STATUSES:
            blockers.append("aerial:evidence_state_status_mismatch")
    elif evidence is True:
        if status not in AERIAL_CONFIRMED_STATUSES:
            blockers.append("aerial:evidence_state_status_mismatch")
    elif evidence is False:
        if status != AERIAL_UNCONFIRMED_STATUS:
            blockers.append("aerial:unconfirmed_survey_must_stay_unconfirmed")
        if doc.get("in_review_queue") is not True:
            blockers.append("aerial:unconfirmed_survey_must_stay_in_review_queue")
    else:
        blockers.append("aerial:evidence_recorded_must_be_boolean_or_null")
    if doc.get("human_review_still_required") is not True:
        blockers.append("aerial:human_review_still_required_must_be_true")
    if doc.get("physical_operation_authorized") is not False:
        blockers.append("aerial:physical_operation_authorized_must_be_false")
    if doc.get("resolves_human_gate") is not False:
        blockers.append("aerial:resolves_human_gate_must_be_false")
    if doc.get("synthetic") is not True:
        blockers.append("aerial:synthetic_must_be_true")
    notice = doc.get("notice")
    if not isinstance(notice, str) or not notice.strip():
        blockers.append("aerial:notice_missing")
    return {
        "source_project": "aerial-workload-study",
        "carrier_class": "synthetic_simulation_review_decision",
        "handoff_id": None,
        "producer": "aerial-workload-study",
        "pinned_digests": {"queue_sha256": queue_sha},
        "human_review_required": doc.get("human_review_still_required") is True,
    }, blockers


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
    schema = doc.get("schema")
    if schema == "base-editing-hub/desk-receipt/2":
        if doc.get("project") not in (None, "base-editing-hub"):
            blockers.append("baseevidence:project_schema_mismatch")
    elif doc.get("project") not in (None, "base-editing-hub", "base-editing-evidence"):
        blockers.append("baseevidence:project_schema_mismatch")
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
        "source_project": "base-editing-hub",
        "carrier_class": "inert_evidence_inventory_receipt",
        "handoff_id": None,
        "producer": doc.get("project") or "base-editing-hub",
        "pinned_digests": pinned,
        "human_review_required": True,
    }, blockers


def _audit_iris_receipt(doc):
    blockers = []
    schema = doc.get("schema")
    expected_project = (
        "reversible-iris-color-change"
        if schema == "reversible-iris-color-change/desk-receipt/2"
        else "iris-color-without-contacts"
    )
    if doc.get("project") not in (None, expected_project):
        blockers.append("iris:project_schema_mismatch")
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
        "source_project": expected_project,
        "carrier_class": "evidence_and_inert_barcode_logistics_only",
        "handoff_id": None,
        "producer": doc.get("project", expected_project),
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
    elif receipt_schema == "bioprinting-workbench/custody-chain/1":
        meta, schema_blockers = _audit_bioprinting_chain(document)
    elif receipt_schema in (
        "baseevidence-desk-receipt/1",
        "base-editing-hub/desk-receipt/2",
    ):
        meta, schema_blockers = _audit_baseevidence_receipt(document)
    elif receipt_schema in (
        "iris-color-without-contacts/desk-receipt/1",
        "reversible-iris-color-change/desk-receipt/2",
    ):
        meta, schema_blockers = _audit_iris_receipt(document)
    elif receipt_schema == "synthetic-aerial-review-decision/1":
        meta, schema_blockers = _audit_aerial_review_decision(document)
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
