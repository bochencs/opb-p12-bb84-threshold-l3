# Search trajectory

`solver_trace.jsonl` is a chronological, redacted selection of 296 events from three original Problem 12 sessions. Times are UTC event times, not inferred job completion times. The local calendar date was December 16, 2026 (UTC+8). A command can precede its result by many minutes. Some polls repeat older observations.

| Stage | UTC on December 15, 2026 | What changed |
|---|---|---|
| 1 | 19:45–19:59 | Checked baseline and work limits. Compared small blocks and directional derivatives, optimized wave packets at 40 then 64 uses, tried full/half/mirror restarts and isolated a three-weight pattern. |
| 2 | 20:57–21:20 | Checked 160-use candidates, developed interval spectral and projection bounds, tested other periods and ranks, tightened rational noise values without changing the rounded 64-use rows. |
| 3 | 21:51–22:11 | Rescaled the large-block recurrence after overflow, shifted the seed, transferred profiles, separated fixed-profile limits from fitted trends, increased projection widths and monitored proofs. |

`request_summary` and `report_summary` are editorial summaries, not quotations. `progress` preserves public progress messages with identifying details removed. `literature` records page actions, not evidence of which passages were read. `edit` lists historical file operations with shortened names; some prototypes were superseded. `command_excerpt` selects command fragments, including commands written into scripts or notes; variables and historical filenames are not a runnable recipe. `checker_excerpt` selects verdict fields. `output_excerpt` samples up to four previously unseen estimate or interval lines per captured output. The selection preserves false or inconclusive trials and provisional estimates; early low-precision printed balls can be wider than the internal sign tests. Use only the final logs for claims.

This is not a raw session dump. It omits transport and environment details, identifying paths, private identifiers, administrative messages, duplicated events, unrelated text and bulk data. The prompts supplied both earlier issue targets, suggested symmetric rank-two Schur blocks and later requested shifted families. The search was not blind. The trace ends before detached large-block jobs completed. Later packaging replays are archived separately in `results/` and `high_n/`, not backdated into the discovery trace.
