# Settlement Run Intake (`experiments/settlement_runs/`)

This directory holds the machine-readable schema, reference fixture, and opt-in promoted contribution bundles (`settlement-sim/contribution/1`) originating from `living-settlement-sim` simulation runs.

## Three-Layer Separation

1. **Player / Session State (`living-settlement-sim` saves & Hub SQLite)**: Remains strictly local session state and is never committed into `humanoid-robotics` or `main`.
2. **Explicit Promotion Bundles (`settlement-sim/contribution/1`)**: Created only when a user or owner explicitly triggers **Promote Run / Direction** (writing locally via Hub onto an isolated `settlement-sim/live` branch) or **Export Contribution Bundle** (downloading/copying a self-contained JSON bundle for an opt-in PR or issue).
3. **Repo-Side Intake Validation (`audit-settlement-run`)**: Every checked-in `.json` contribution file in this directory is validated by `humanoid_robotics.settlement_intake` in CI and local checks.

## Required Safety & Provenance Guarantees

- `schema` must be `"settlement-sim/contribution/1"`.
- `sim_sha` and `repo_sha` must be valid, non-zero 40-character lowercase hex git commit SHAs (`"0" * 40`, `"auto"`, `""`, and `"unknown-offline"` are rejected).
- `save_id` must identify the source save slot/revision without leaking raw save dumps (`living-settlement-sim/save/*` payloads, `economy`, `weather`, etc. are rejected).
- `simulation_only` must be `true`, `human_review_required` must be `true`, `physical_operation_authorized` must be `false`, and `manufacturing_release` must be `false`.
- Duplicate JSON keys, `NaN`/`Infinity`, prototype-pollution keys (`__proto__`, `constructor`, `prototype`), NUL bytes, payloads exceeding 1 MiB, and host path tokens are rejected fail-closed.

## CLI Validation

```sh
PYTHONPATH=src python3 -B -m humanoid_robotics audit-settlement-run experiments/settlement_runs/
```
