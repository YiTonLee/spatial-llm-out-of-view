# Team results, release team-v1.1: central summary (2026-12-10)

**Plain version.** Each teammate ran one domain and submitted their results. Here the integrator re-marked every
answer from the private prediction files, rather than trusting each teammate's own scores, and checked that every run
used the approved release. All 5 runs pass. In no domain did a 7B-written note or a tool reliably help the 3B, so no
tool is adopted. The 7B answering alone is the best option on D2 and D3; on D1 and D4 nothing beats the 3B alone.

**Technical version.** `summary.json` is from
`python -m tools.team_merge summarize --root results/team_2026_12_09 --private <private predictions> --bundles <bundles>`
run on `evidence-pipeline` at `cb06c5b` (after PRs #10, #11, #12, #14). Kind `authoritative`: 5 runs, 0 excluded,
all `centrally_rescored` and `eligible_for_claims`. All numbers are on dev items. Intervals are 95% paired bootstraps
over media groups (10,000 resamples, seed 1). Rules: `docs/gates/team_tool_pilot_v1.md`.

## Accuracy (%)

| Arm | D1 video (154) | D2 photos (300) | D3 charts, DePlot (300) | D3 charts, vlm_readout (300) | D4 (300) |
|---|---:|---:|---:|---:|---:|
| 3B alone | 46.1 | 84.3 | 72.7 | 72.3 | 37.7 |
| 7B alone | 46.1 | **86.7** | **80.0** | 79.3 | 37.3 |
| 3B + 7B note, no tool | **48.7** | 78.7 | 73.7 | 74.7 | 30.7 |
| 3B + note of another question | 40.3 | 78.0 | 69.0 | 69.3 | 37.3 |
| 3B + note, tool always | — | 77.3 | 77.7 | 77.3 | 31.7 |
| 3B + note, 7B chooses the tool | — | 79.0 | 77.3 | 77.3 | 31.0 |
| D1 only: 7B lists facts, then answers | 46.8 | | | | |

## Tool adoption (tool always − note without tool; rule: ≥ +2.0 and CI lower bound > 0)

| Domain | Tool | Gain [95% CI] | Fixes / breaks | Decision |
|---|---|---|---|---|
| D2 | Grounding DINO detector | −1.3 [−4.7, +2.0] | 12 / 16 | not adopted |
| D3 | DePlot table (decision run) | +4.0 [0.0, +8.0] | 26 / 14 | not adopted (borderline: lower bound exactly 0) |
| D3 | vlm_readout table (earlier run) | +2.7 [−0.7, +6.3] | 18 / 10 | not adopted |
| D4 | predicted-box crop | +1.0 [−3.0, +4.7] | 19 / 16 | not adopted |
| D1 | none (timeline tool not delivered) | — | — | — |

## Runs

| Domain | Run | Member |
|---|---|---|
| D1 | `yitong-d1-frozen-dc66195636a2-20261209T193624Z-73edc3` | YiTong |
| D2 | `nate-d2-frozen-56fbde7f41ad-20261209T073959Z-0160ad` | Nate |
| D3 | `elaine-d3-frozen-44edd943b897-20261209T203353Z-d437b1` (DePlot, decision run) | Elaine |
| D3 | `elaine-d3-frozen-a36d76b190de-20261209T153619Z-858902` (vlm_readout) | Elaine |
| D4 | `yitong-d4-frozen-8b8876db525b-20261209T191600Z-1663e8` | YiTong |

## Notes

- D3 backend: DePlot won the table-fidelity check (84.6% vs 69.4% mean match on 100 charts), so its run is the
  decision run. The vlm_readout run is kept as a record.
- D2 and D4: the 7B's note without a tool *lowers* the 3B's accuracy (D2 −5.7 [−10.4, −1.0], D4 −7.0 [−12.0, −2.0]
  for note vs 3B alone).
- Training (LoRA tool-use, RL) is deferred until after the freeze; team-v1.1 has `collect`/`train`/`evaluate`
  switched off.
- Known scorer limitation (D3 audit): 9 of 40 audited wrong answers are format mismatches such as 92 vs 0.92; they
  affect every arm. The scorer is not changed within team-v1.1.
- The private prediction files are not in git. Their SHA-256 values are recorded in each run's `run_manifest.json` (`predictions_sha256`).
