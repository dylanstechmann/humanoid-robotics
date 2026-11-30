# Manifest pin refresh (2026-11-30, agent-run)

Agent-run update pending owner review. Relative to `a5b36d1`, the 2026-11-30
multi-repo producer rounds changed five sibling files pinned across the three
link manifests: 1 `planned_adapter` row in `interfaces/portfolio-links.json`
and 4 `evidence_reference` rows across `interfaces/wave2-portfolio-links.json`
and `interfaces/wave4-portfolio-links.json`. Each recorded `expected_sha256`
was refreshed to the settled sibling bytes (verified read-only with
`sha256sum`). No `active_input` pin (all 21 unchanged), `status`,
`relationship` or `boundary` field changed, `active_inputs_compatible` stayed
`true` in all three manifests, and `audit-links` reports 15/15 + 19/19 + 19/19
= 53/53 matching pins. The archived
`/workspace/portfolio-coordination-2026-11-30/portfolio-replay.json` was not
touched.

| Manifest | Artifact | Status | Pin transition (relative to `a5b36d1`) | Producer change |
| --- | --- | --- | --- | --- |
| `interfaces/portfolio-links.json` | `organoid-phenotyping/src/organoidphenotyping/agreement_receipt.py` | `planned_adapter` | `a28f9e155dbd8d2a256813c7671ac9b256f139a9767a69ae6c773ac9f9ecacc1` (`24c90c3`) → `97fa396d71ae6fe8f883d988a462c10fe10602ec7f26de5a659d5e136999a3a6` (`1d32afb` / `f713988`) | Organoid phenotyping producer: per-split image overlap coverage and output-conflict checks (`1d32afb`), preserved unchanged at `f713988`. |
| `interfaces/wave2-portfolio-links.json` | `organoid-oxygen-lab/src/oxygenlab/phenotyping_intake.py` | `evidence_reference` | `f8220d4e05761128c0e90ca8a7b2d62173faf25d97bf9eb314566a95b22f91c4` (`5141ed2`) → `e578441f0870d689e5cab71f0d489703723cac6c98b6fb9dc57c8259d6a47d23` (`cfb1861` / `a026bb0`) | Organoid oxygen-lab producer: even-sample median bounds verification in phenotyping intake (`cfb1861`), preserved unchanged at `a026bb0`. |
| `interfaces/wave2-portfolio-links.json` | `organoid-phenotyping/src/organoidphenotyping/oxygen_size_export.py` | `evidence_reference` | `bb4ed9f7db7d12b7dd701b8a67fed593e7f767c4580993909e1e79b97705b4f1` (`24c90c3`) → `70c8b089b74efb6dcfddc3c628910cca3be486c5e151bfe5cb2c6337943f8b52` (`1d32afb`) → `54de565bd2501df1369ecb084b3ee3cd6ce577958dfe0b7998846664ab717d1c` (`f713988`) | Organoid phenotyping producer: first updated in `1d32afb` (overlap/output-conflict checks), then updated in `f713988` with fail-closed specimen/biological-unit identity cross-checks and legacy zero-area frames carried as measured-with-no-objects (missing stays missing); handoff outputs stay byte-identical on identical inputs (95/95 tests green). |
| `interfaces/wave4-portfolio-links.json` | `rural-florida-agriculture/src/floridafarm/storm_sequence.py` | `evidence_reference` | `c5756d0b0281fa90639f616328c3cd7a76ed21708cfc1c7d364f2d212c294cf4` (`da4f6db`) → `43cd2da88c7f41d9e7b57dec116261ca5ef811175b53195c4507ee8b08f2e3a9` (`d9f48c8`) | Farm storm-sequence producer: adds explicit missing-record markers (`storm_sequence.py` serializes `yard_tasks_status: "missing"` in receipt JSON only on missing days, alongside `totals.yard_task_records_missing` and `yard_totals_complete: false`, so complete receipts remain byte-identical) and the opt-in `synthetic-farm-storm-sequence-report/1`; the archived 3-day receipt regenerates byte-identically (`587c9cff…`); 102/102 tests green. |
| `interfaces/wave4-portfolio-links.json` | `artificial-womb-models/src/wombmodels/habitat_duty_sweep.py` | `evidence_reference` | `b756f14d74c44f0a5fc0813ead2419e9070260b466d3642a37088d45c0c0e8df` (`a0f7f8b`) → `5dcfd3dd5c9183cf3981ebdfcff58ec0be987abe6b5c1796c93a6f80e14b6cf7` (`464ed29`) | Womb missing-channel producer: completed the strict-inventory bundle-verification refactor and added additive missing-channel/per-channel uncertainty handling through the habitat duty sweep (missing stays explicit; the sweep refuses to impute); 899 tests green; existing fixture/command data outputs stay byte-identical. |

All five refreshes were verified against the settled sibling files and
re-checked immediately before and after editing the manifests. The
`audit-storm-receipt` consumer pins (receipt `587c9cff…`, sequence `17e31b49…`,
component manifest `e295a1fd…`) are unchanged and its archived-receipt output
remains byte-identical (`d6e221e9…`).
