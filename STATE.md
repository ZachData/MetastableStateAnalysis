# STATE — read this first, and only this, to start

**Last updated:** 2026-12-17 14:29 (your "keep going until 4pm": (s3t) read; X20a read; X20d and X3g on the GPU; X3g frozen by you with two amendments; Hapax s2 stable; PR #487). **Overwrite this line.**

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
| Active | Nothing running (12-17 08:58; X19′'s records of record are now the round-2 re-runs, `status-C.md` "Re-runs after CodeRabbit on #486"). **Closed 12-17, X19′** (X19's open rows; 4-unit budget; `status-C.md` "X19′ on one page"): X19a″ **"a repulsive field"** (the symmetric part turns too, E2_sym 0.50 → 0.21; non-normality is the init's); X19a′ **"a data subspace"** (410m 1000: PCs 1–10 alike, PC 1 not special: corrects X19a there); X19g′ **"one head's"** (`L7H8`) |
| Running | **X3g** (queue `Mets_hdd_storage/c8p/x3g_queue.sh`, from 14:40 at `db582e84` (after two fixes); ≈ 80 GPU-min (measured); log `x3g_queue.log`; `design-C5x3g.md`, amended 14:10). Check: `pgrep -f x3g_queue`. **`Mets-work` stays on this branch until it exits; never edit `c5_x3g.py` meanwhile** |
| Read 12-17 | **X20d**: **"both"** (the re-read arm's "lower" is thin: its controls moved less), unequal: copying loses 49–65 % without the transport block and ≈ 1 % without the re-read block, which holds every eigenvalue and the turn (`status-C.md` "X20d on one page"). **C8′ (s3t)** (X6c; X6 closed at 7 units): **"mostly in their first moment"**, share_m 0.72 [0.67, 0.76]; not additive; a re-run differs by −0.09 per item (noise floor) (`status-C.md` "C8′ (s3t)"). **X20a** (your rotation question): **"not rotation; transport between subspaces"**: 84 % of a turned head's write leaves the space it reads (`status-C.md` "X20a on one page"). **X19f** (240 (a)): **"not linked at 256"**: every state's step pushes the heads toward the turn (and the way each turns, r 0.74), but the excess-removing m pushes further than A0's own (`status-C.md` "X19f") |
| Next | **S4′ U3** (234 (b) floor 2 × init, 235 (b), 236 (c)); X3g's read (running); X20's and X6's close-outs (owed). X19a‴ and X19g″ are X19's Parked rows: yours to open (242 (b)) |
| Last closed | 12-16's (X19, C8′ (s3p)–(s3r)): `docs/state_log.md` "Active row, moved 2026-12-17 06:20" |
| Paused / closed | 1d paused; 1e, Phase 10, Tracks N, T, S closed (`docs/state_log.md`) |

## Blocked on the user

*Open items only, one line each; full texts in `docs/state_log.md` (decided items, and the pre-rewrite copy). Numbers stay stable.*

- 2, 5, 6, 7, 9, 11, 12, 19, 40, 78, 158, 163–165, 215, 220–223, 226: older, still yours; moved to `docs/EXTENDED_STATE.md` §5 on 12-12.
- 231. **C10 after U2:** (a) and (d) **taken on your "continue" as recommended (C10 U2, closed; confirm)**. (c) **run as C10 U3 (frozen by you, closed 12-15; 238)**. Open: (b) L3 under another readability rule (post hoc; a paired bootstrap, #478 review 3); (e) F½'s dip at 384 (half-rate flat dips about as deep as A0, earlier; post hoc, U2 Parked).
- 238, 239 decided by you 12-15 (C10 X5b beside U4; U4 frozen with single layers): `state_log.md` "Decided 2026-12-15 16:30".
- 243 (c) (s3t) re-runs one diagonal pair (its gap sets the read's allowance) and 244 (a) S4′ reports both floors: decided by you 12-17 by 11:28 (`state_log.md` "Decided 2026-12-17 by 11:28").
- 234–237, 240–242 decided by you 12-17 by 09:33, in session (`state_log.md` "Decided 2026-12-17 09:33"): **234 (b)** floor amended post hoc to 2 × init (≈ 0.011); **235 (b)** each arm's own objective; **236 (c)** Q2′ on read rises as description, "no rise" reported both ways; **237 (a)** X3g designed as a unit; **240 (a)** X19f amended and read; **241 (b)** spike check at every corner, **X6 extended to a 7th unit: X6c**, then closes; **242 (b)** a budget-closed thread's Parked rows wait for you.
- 232. **After C8′ (s3v):** (d), (a), and X6b, d, e taken on your "continue" ((s3d), (s3f) 0.19, (s3g) 0.59, (s3p)–(s3r)): **confirm**; (b) yours 12-15, read as (s3m). Full text: `state_log.md` "Blocked 232, moved 2026-12-17".

## Open PRs and branches

#483–#486 open; **this session's `claude/decide-1217`** (`Mets-work`, PR #487) branches from #486's tip, so it carries all five: **merge only the newest (#487)**; the (s3t) read landed on it (14:27). Merge it after X20d and X3g land or after their queue is stopped: the queue imports from this branch. Worktrees on disk: `Mets-work`, `Mets-docs`. Merged branches deletable (yours): list in `state_log.md` 2026-12-09 21:55. `./scripts/status.sh` prints CI, smoke and PRs.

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

- **`../Mets-work` holds `claude/decide-1217` and must stay on it until `x3g_queue.sh` exits** (it imports code from it at each step). Never edit `c8ps3[pqrtu]_train.py` or `c8ps3t.py` (hashes in `meta.json`, `wrapper.json` and the read; `c8ps3t.py` was last amended before any record, 243 (c)). A runner that hashes its own source per record (`x19*.py`, `c10_*.py`, `s2.py`) freezes that file until it exits (LESSONS 3, 12-16). Check a queue with `pgrep -f '^bash ./queue_u2'` (anchored: LESSONS 2).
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
