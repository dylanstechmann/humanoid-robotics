# Manifest pin refresh (2026-12-01, agent-run)

Agent-run update pending owner review. Relative to the 2026-11-30 refresh round,
the settled `aerial-workload-study` wave-2 producer extension changed
`domain_survey_evidence.py` in that sibling worktree, leaving one
`evidence_reference` row in `interfaces/wave2-portfolio-links.json` stale at the
pre-extension value. Following the 2026-11-30 process, the recorded
`expected_sha256` was refreshed to the settled sibling worktree bytes (verified
read-only with `sha256sum` immediately before and after editing the manifest).
No `active_input` pin (all 21 unchanged), `status`, `relationship` or `boundary`
field changed, `active_inputs_compatible` stayed `true` in all three manifests,
and `audit-links` reports 15/15 + 19/19 + 21/21 = 55/55 matching pins. The aerial
snapshot was recorded against aerial base `5425acf1`. The [producer review revision](https://github.com/dylanstechmann/aerial-workload-study/blob/1a57574923576c9c8f5c5fe57f4586d4225fdd70/domain_survey_evidence.py) contains the same pinned bytes.

| Manifest | Artifact | Status | Pin transition | Producer change |
| --- | --- | --- | --- | --- |
| `interfaces/wave2-portfolio-links.json` | `aerial-workload-study/domain_survey_evidence.py` | `evidence_reference` | `3455901ce46c5ce000e9cb6df2e8dd669b14541490e90d5c2fedb5e0f05ff396` (pre-extension bytes) → `5d866fb01f977e7d74f68f0c2342aebbe8e1366bdce44af534473a32381c42e6` (settled worktree) | Aerial wave-2 extension: in-repo smoke pin for the documented command output (current stdout `09972b61…`; historical `5b77d0d2…` recorded with reason) and the `habitat-site` target mode validating `synthetic-habitat-resources/1` with fail-closed authorization flags and the vendored habitat fixture. The three existing modes stay byte-identical (`e2bc10a9…`). |

The refresh was verified against the settled sibling worktree file and
re-checked immediately before and after editing the manifest. The
`audit-storm-receipt` consumer pins (receipt `587c9cff…`, sequence `17e31b49…`,
component manifest `e295a1fd…`) are unchanged and its archived-receipt output
remains byte-identical (`d6e221e9…`).
