# STATE — read this first, and only this, to start

**Last updated:** 2026-12-20 20:40 (your 20:35 answers before an absence: 256, 257 (a); the queue after X19c; delegated freezes until the queue is dry; PR #492). **Overwrite this line.**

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
| Active | **Nothing running; GPU free** (16:45). **Closed 12-20:** C8′ (s3x) Stage 1 (below); earlier today C8′ (s3i), (s3w), C5 M1af, M1ag, X19h″, C10 U2r (`state_log.md` "Moved 2026-12-20 16:50") |
| Read 12-20 | **C8′ (s3x) Stage 1** (255 (b), frozen 16:15): **"none orders"**: at A0's 256 weights neither the foreign step's curvature (K1), descent (K2) nor second-order ΔL (K3; out of its range at ‖ηd‖ ≈ 4, so ≈ K1: #492 challenge) orders S over the six states (largest \|ρ\| 0.49, rule ≥ 0.9); the v-only λmax(D_X H) neither (−0.26); beside, post hoc, the **actual** one-step ΔL neither over six (+0.20) but **−1.00 over the four rebuilt** (a lean; 257). **The C8′ foreign-state line closes at "a spread nothing measured predicts"** (the design's exit; Stage 2 not proposed). `status-C.md` "C8′ (s3x)" |
| Next | **X19c** (frozen 16:15 as recommended; ≈ 1.5 GPU-h; `design-X19c.md`): a fresh session (its runner is new code). Then, in your order (20:35): **X18** (B4/B5/A3, the joint timeline), **X19d** (design drafted only, as a ROADMAP §8 candidate; not frozen or run), **X1e Parked** (what in m sets the amount; reopens C8′ on your word), **X13** (C8′ (d)–(g)). Each opens with a design (exit, budget, calibration gate) |
| Delegation (20:35, until you are back) | **Claude may freeze a design at its own recommendation and run it**, recorded "frozen by Claude, delegated" and listed for your review in `state_log.md` "Delegated freezes". Limits: tier 1 only; never the registry; never a choice a Blocked item reserves for you; X19d draft only; no GPU cap; stop when the queue above is dry |
| Last closed | 12-16's (X19, C8′ (s3p)–(s3r)): `docs/state_log.md` "Active row, moved 2026-12-17 06:20" |
| Paused / closed | 1d paused; 1e, Phase 10, Tracks N, T, S closed (`docs/state_log.md`) |

## Blocked on the user

*Open items only, one line each; full texts in `docs/state_log.md` (decided items, and the pre-rewrite copy). Numbers stay stable.*

- 2, 5, 6, 7, 9, 11, 12, 19, 40, 78, 158, 163–165, 215, 220–223, 226: older, still yours; moved to `docs/EXTENDED_STATE.md` §5 on 12-12.
- 231, 232, 234–237, 240–257 decided by you (12-17 to 12-20; 256, 257 (a) at 20:35): `state_log.md` "Blocked pointers, moved 2026-12-20 14:15", "Decided 2026-12-20 16:15", "Decided 2026-12-20 20:35".
- Merge **#492 alone** (it carries #483–#491; clears the smoke's red), then pull the main tree: it is on 2026-11-07's `main`, so only the newest branch holds the current STATE.
- `Mets_hdd_storage` is at 82 % by `df` (12-20 20:30), over your ≤ 80 %: what to free is yours.

## Open PRs and branches

#483–#491 open; `claude/spec-1220` is #491 (carries #483–#490; the nightly smoke's red on `main` is the Lanczos test fixed in #488, so it clears on the merge). **`claude/s3i-1220`** (`Mets-docs`, PR #492: #491's stand-in review, (s3w), (s3i); then the 16:15 answers and C8′ (s3x)) stacks on it, so its PR carries all: **merge only the newest**. CodeRabbit skips PRs over 100 files (#488, #489; stand-in local reviews recorded on them). **Do not switch `Mets-work`'s branch while the GPU chain runs** (every queue runs from that tree). Worktrees on disk: `Mets-work`, `Mets-docs`. Merged branches deletable (yours): list in `state_log.md` 2026-12-09 21:55. `./scripts/status.sh` prints CI, smoke and PRs.

## Where things stand (one line each)

- Queue beyond this week, uncapped: `docs/EXTENDED_STATE.md`. Plan and why: `docs/ROADMAP.md` (Tracks A / B / C, §8 candidates, §10 decisions).
- Pages: X19 and X19′, C8′ below; older ones (overview, repulsive phases, C5 chain, prompt library, C10 U3) in `docs/EXTENDED_STATE.md` §4.
- X19, the OV turn (12-16): https://claude.ai/artifact/1uAPhjkM7s2yKEETgzNaQn; X19′ (12-17): https://claude.ai/artifact/RB3GMZ5xdM4jro1QantU2M
- X19g″ and X19h, the IOI floor inside the OV turn (12-19): https://claude.ai/artifact/5Xq7k6zewBK8ndJfdpbwrM
- C8′ (c), early sharpness: plain-words explainer, top-12 spectrum, head map, PCA / t-SNE / UMAP (12-20): https://claude.ai/artifact/LYURYBvERpXmMmRb5NL3oJ
- Registry: 52 entries; one adjudication (P-A5); P-SCH1–12 scored in their notes (5 held, 7 failed); `claims/EVALUABILITY.md`; CLAIM-C withdrawn 2026-11-01.
- Mutation testing: scores and reasons in `docs/state_log.md` "Mutation testing, per module" and the slimming entry of 2026-12-09.
- Cards `docs/PHASES.md`; literature `docs/lit_ledger.md`; cost `docs/cost_log.md`.
- `results/p2d_pilot` (main tree) is quarantined: do not open.

## Machine

Local box, `/run/media/system/WDS_500`: conda `mets` (`miniforge3/envs/mets/bin/python`); an RTX 3080 the scripts hide (`CUDA_VISIBLE_DEVICES=""`), used for new forward passes and torch sweeps (`docs/compute_profile.md` "The GPU"). Env: `HF_HOME=<main>/data/hf HF_HUB_OFFLINE=1 HF_HUB_DISABLE_XET=1 METS_RESULTS_DIR=<main>/data/phase12`, plus `METS_REPO=$PWD METS_DATA=<main>/data` from a worktree. Storage: `Mets_hdd_storage` (→ `SSUNG_1TB`; ≤ 80 % full by `df`, yours 12-08), `HDD_1TB/mets_data`. pdfLaTeX `~/.local/bin/pdflatex`.

## Hazards (history: `LESSONS.md`)

- **`../Mets-work` holds `claude/spec-1220`** (the s3i queue runs from it; `../Mets-docs` holds `claude/s3i-1220`, this session's); `x19g2.py` hashes its pass into its records (`meas`); `s4p_u3.py`, `x21f.py`, `x21e.py` hash themselves into their records: an edit stales them. Never edit `c8ps3[pqrtu]_train.py`, `c8pforeign_train.py` or `c8ps3t.py` (hashes in `meta.json`, `wrapper.json` and the read; `c8ps3t.py` was last amended before any record, 243 (c)). A runner that hashes its own source per record (`x19*.py`, `c10_*.py`, `s2.py`) freezes that file until it exits (LESSONS 3, 12-16). Check a queue with `pgrep -f '^bash ./queue_u2'` (anchored: LESSONS 2).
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
