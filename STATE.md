# STATE — read this first, and only this, to start

**Last updated:** 2026-12-18 06:51 (your "continue from state for a minimum of 10hrs", 05:19–≥ 15:19: X3g read; smoke fixed; **S4′ closed** (U3 refused, U3b on 245 (b): Qc′ "content"); **X21 closed** (X20f refused, X20e, X20g "both")). **Overwrite this line.**

## What this is

Metastable clustering of tokens in transformer residual streams (Geshkovski et al.'s particle
picture), measured on Pythia checkpoints, with pre-registered predictions (`claims/registry.json`).
One solo researcher (the user) + Claude. Tier 1 = exploratory, unregistered.

## Direction check (2026-12-03, the user's "not just following blindly")

| | |
|---|---|
| Holds up | The energy break (128–512) and OV's repulsive turn (1000–2000) on 410m; per-cluster effects are small (ROADMAP §1) |
| The product | The paper (`trackC_writeup/paper/`, canonical 215 (a)); no paper focus, research continues (214 (c)); venue, posting yours |
| Process | Each unit = PR + CodeRabbit; `/challenge-pr` on substantive PRs only (213 (a)); **one PR per session, not a stack; merge only the newest** (`LESSONS.md` 8) |

## Now

| | |
|---|---|
| Active | Nothing running (06:51). **Closed 12-18:** S4′ (at its exit; `status-S.md` "S4′ on one page"), X21 (4 of 4; `status-C.md` "X21 on one page"). **Closed 12-17:** X20, X6, X19′ (`docs/state_log.md` "Active row, moved 2026-12-17 14:54") |
| Read 12-18 | **C5 X3g** (237 (a), frozen by you): **"less than baseline"**: identical tokens in one text part less than after an unrelated text (centred R_24 0.24–0.28 at 512, 0.64–0.65 at 4000; all six cells). **Not more than generic context dependence** (`status-C.md` "C5 X3g on one page"). **Smoke red 12-18 was a test**: a planted eigenvalue on the SLQ threshold; fixed (LESSONS 4). **S4′ U3** refused by its gate; **U3b** (245 (b)) sharpened it: passes on 3 of 3, the rule outputs "content", **but that gate cannot fail once evaluable** (247); K-composition seen in weights (ω 0.30–0.59, Haar max 0.08) (`status-S.md` "S4′ unit 3"). **X21 X20f refused** (its rule mixes units, mine; 246 D5 (b); keys/queries over values, as the layers' other heads: not specific); **X20e "comparable"** (A's part 0.69 of S's at 1000, but generic: 0.59 at step 0); beside, A moves same-id pairs *apart* from 512 ; **X20g's rule outputs "both"** (your freeze), **but V's null fails at its gate** (248); the parting (null passes) falls when the transport block is dropped, 512–4000 (`status-C.md` "X21 on one page") |
| Next | Nothing queued that is mine to open: `docs/EXTENDED_STATE.md` §1's open rows are yours (X1c, X3s, X3t; X19a‴, X19g″ under 242 (b)), and ROADMAP §8's candidates are unscheduled |
| Last closed | 12-16's (X19, C8′ (s3p)–(s3r)): `docs/state_log.md` "Active row, moved 2026-12-17 06:20" |
| Paused / closed | 1d paused; 1e, Phase 10, Tracks N, T, S closed (`docs/state_log.md`) |

## Blocked on the user

*Open items only, one line each; full texts in `docs/state_log.md` (decided items, and the pre-rewrite copy). Numbers stay stable.*

- 2, 5, 6, 7, 9, 11, 12, 19, 40, 78, 158, 163–165, 215, 220–223, 226: older, still yours; moved to `docs/EXTENDED_STATE.md` §5 on 12-12.
- 231. **C10 after U2:** (a) and (d) **taken on your "continue" as recommended (C10 U2, closed; confirm)**. (c) **run as C10 U3 (frozen by you, closed 12-15; 238)**. Open: (b) L3 under another readability rule (post hoc; a paired bootstrap, #478 review 3); (e) F½'s dip at 384 (half-rate flat dips about as deep as A0, earlier; post hoc, U2 Parked).
- 234–237, 240–244 decided by you 12-17: `state_log.md` "Decided 2026-12-17 09:33", "Blocked pointers, moved 2026-12-18 06:20".
- 245, 246 decided by you 12-18 06:32 in session: **245 (b)** a temperature-scaled P plant from S4′'s reserve unit (U3b); **246 frozen as proposed** (X20g runs; X20f recorded "refused"). Texts: `state_log.md` "Decided 2026-12-18 06:32".
- 247. **Qc′'s gate cannot fail once a plant is evaluable** (`/challenge-pr` r2 on #488; `status-S.md` "S4′ unit 3b"): a plant's partner is its own argmax by construction (0 content-only pairs in all 35). (a) record Qc′ as described, not read ("content" = the residual-stream term); (b) keep "read, post hoc twice"; (c) a graded plant (P + c·C mixes) as a new unit. **Recommend (a).**
- 248. **X20g's V null fails at its gate** (3 of 5 null draws "lower" vs ≥ 4 of 5 "as its controls"; `status-C.md` "X21 X20g"): (a) X20g refused on calibration for V, the parting kept as description; (b) keep "both" with the caveat. **Recommend (a).** Also: C10 U3/U4's V labels were never null-checked; re-check from records (CPU minutes)?
- 232. **After C8′ (s3v):** (d), (a), and X6b, d, e taken on your "continue" ((s3d), (s3f) 0.19, (s3g) 0.59, (s3p)–(s3r)): **confirm**; (b) yours 12-15, read as (s3m). Full text: `state_log.md` "Blocked 232, moved 2026-12-17".

## Open PRs and branches

#483–#487 open; **this session's PR #488** (`claude/x3g-1218`, `Mets-work`) branches from #487's tip, so it carries all six: **merge only #488**. **CodeRabbit did not review #488** (asked twice; it answers "Verify needs a billing update"; #487 was reviewed): yours. Worktrees on disk: `Mets-work`, `Mets-docs`. Merged branches deletable (yours): list in `state_log.md` 2026-12-09 21:55. `./scripts/status.sh` prints CI, smoke and PRs.

## Where things stand (one line each)

- Queue beyond this week, uncapped: `docs/EXTENDED_STATE.md`. Plan and why: `docs/ROADMAP.md` (Tracks A / B / C, §8 candidates, §10 decisions).
- Pages: X19 and X19′, C8′ below; older ones (overview, repulsive phases, C5 chain, prompt library, C10 U3) in `docs/EXTENDED_STATE.md` §4.
- X19, the OV turn (12-16): https://claude.ai/artifact/1uAPhjkM7s2yKEETgzNaQn; X19′ (12-17): https://claude.ai/artifact/RB3GMZ5xdM4jro1QantU2M
- C8′, Adam state and the overshoot (12-16): https://claude.ai/artifact/3Hfnfc4KfhKyzLB6nURbge
- Registry: 52 entries; one adjudication (P-A5); P-SCH1–12 scored in their notes (5 held, 7 failed); `claims/EVALUABILITY.md`; CLAIM-C withdrawn 2026-11-01.
- Mutation testing: scores and reasons in `docs/state_log.md` "Mutation testing, per module" and the slimming entry of 2026-12-09.
- Cards `docs/PHASES.md`; literature `docs/lit_ledger.md`; cost `docs/cost_log.md`.
- `results/p2d_pilot` (main tree) is quarantined: do not open.

## Machine

Local box, `/run/media/system/WDS_500`: conda `mets` (`miniforge3/envs/mets/bin/python`); an RTX 3080 the scripts hide (`CUDA_VISIBLE_DEVICES=""`), used for new forward passes and torch sweeps (`docs/compute_profile.md` "The GPU"). Env: `HF_HOME=<main>/data/hf HF_HUB_OFFLINE=1 HF_HUB_DISABLE_XET=1 METS_RESULTS_DIR=<main>/data/phase12`, plus `METS_REPO=$PWD METS_DATA=<main>/data` from a worktree. Storage: `Mets_hdd_storage` (→ `SSUNG_1TB`; ≤ 80 % full by `df`, yours 12-08), `HDD_1TB/mets_data`. pdfLaTeX `~/.local/bin/pdflatex`.

## Hazards (history: `LESSONS.md`)

- **`../Mets-work` holds `claude/x3g-1218`**; `s4p_u3.py`, `x21f.py`, `x21e.py` hash themselves into their records: an edit stales them. Never edit `c8ps3[pqrtu]_train.py` or `c8ps3t.py` (hashes in `meta.json`, `wrapper.json` and the read; `c8ps3t.py` was last amended before any record, 243 (c)). A runner that hashes its own source per record (`x19*.py`, `c10_*.py`, `s2.py`) freezes that file until it exits (LESSONS 3, 12-16). Check a queue with `pgrep -f '^bash ./queue_u2'` (anchored: LESSONS 2).
- While a PR is unmerged the hook prints `main`'s STATE; read the PR tip's (`LESSONS.md` 1; hook fix yours).
- "The repulsive phase" is two measurements (token-level, weight-level): say which.
- From a worktree set `METS_DATA=<main>/data`; untracked files (PDFs, `data/`) live only in the main tree.
- `git fetch` and recheck HEAD before every commit. Push with the default SSH key; never set `GIT_SSH_COMMAND`.
- PRs target `main`; confirm a merge with `git merge-base --is-ancestor <tip> origin/main`; after merging main into a branch run `python scripts/merge_drops.py`; resolve conflicts locally, never in GitHub's editor.
- Open the first output and check it is populated before a batch; check the tree before trusting a doc.
- `./scripts/check.sh && git commit`, never `;`. A headless `/challenge-pr` exiting 0 may have posted nothing.
- An edit to a module under mutation testing can stale an accepted reason: re-run mutmut, never paste a hash.

## Map (open only what the task needs)

Phases → `INDEX.md`; detail and re-runs → `<phase>/status-N.md`; history → `PROJECT.md` via
`docs/index/PROJECT.idx.md`; rules' reasons → `LESSONS.md`; STATE's old text → `docs/state_log.md`
(grep, never read whole); records → `core/records.write_record`, trainers → `core/train_guard.py`.
