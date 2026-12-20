# STATE — read this first, and only this, to start

**Last updated:** 2026-12-20 10:35 (your request: the sharpness artifact explained and its eigenvalues mapped; s3i relaunched 10:18). **Overwrite this line.**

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
| Active | **GPU chain** (`Mets_hdd_storage/c8p/*.log`): (s3w) read done 08:44 → **C8′ (s3i)** (251 (c); ≈ 3.5 GPU-h), **died of CUDA OOM at 08:45 beside this session's Lanczos job, relaunched 10:18** (partial run kept as `s3i/I256.oom-0845`; LESSONS 3). **Done 10:35 (your request):** C8′ (c)'s top 12 eigenpairs, head map, PCA / t-SNE / UMAP (`status-C.md` "C8′ (c) on one page"). Designs frozen on your 05:07 opening (Blocked 253). **Closed 12-20:** C5 M1af, M1ag, X19h″, C10 U2r (below). 12-19's: `state_log.md` "Moved 2026-12-20 05:55" |
| Read 12-20 | **C5 M1af** (X3s): "does not remove them" (every MLP window, raw, 1000). **C5 M1ag** (X3t): "draw-dependent" (matched placebo 0.24–0.52 of R). **X19h″**: "not shown" (OV flip/half flip at IOI's floor inside the same-head null on 8 of 8 cells; beside, above every size-matched other-head draw on 7). **C10 U2r** (231 (b), (e); description): L3 stays "unread" under a paired rule (seed 1 unreadable; the rule's null sits at the bar, #490 review); F½ turns at 384 (0.43), nearly as deep as A0 at 1000 and deepest in layer 4 as A0 (`status-C.md` "C10 U2r on one page") |
| Next | The queue above; then X19c's design draft (your spare-time pick: proposal only, the freeze yours) and the session's stand-in review |
| Last closed | 12-16's (X19, C8′ (s3p)–(s3r)): `docs/state_log.md` "Active row, moved 2026-12-17 06:20" |
| Paused / closed | 1d paused; 1e, Phase 10, Tracks N, T, S closed (`docs/state_log.md`) |

## Blocked on the user

*Open items only, one line each; full texts in `docs/state_log.md` (decided items, and the pre-rewrite copy). Numbers stay stable.*

- 2, 5, 6, 7, 9, 11, 12, 19, 40, 78, 158, 163–165, 215, 220–223, 226: older, still yours; moved to `docs/EXTENDED_STATE.md` §5 on 12-12.
- 231. **C10 after U2:** (a) and (d) **taken on your "continue" as recommended (C10 U2, closed; confirm)**. (c) **run as C10 U3 (frozen by you, closed 12-15; 238)**. (b) and (e) **run on your 12-20 05:07 spare-time pick as C10 U2r (closed, description)**: L3 stays "unread" (seed 1); F½'s dip is real. Nothing of 231 is left open: close it?
- 234–237, 240–244 decided by you 12-17: `state_log.md` "Decided 2026-12-17 09:33", "Blocked pointers, moved 2026-12-18 06:20".
- 245–249 decided by you 12-18 in session (245 (b), 246 frozen, 247 (c), 248 (a), 249 (b)): `state_log.md` "Decided 2026-12-18 06:32", "… 08:05", "… 09:13", "Blocked pointers, moved 2026-12-18 09:58".
- 250 decided by you 12-18 11:40: **frozen as proposed** (X1c runs); of §1's open rows you opened **X19a‴** only. Text: `state_log.md` "Decided 2026-12-18 11:40".
- 251. **After X1c and X19a‴:** (a) closed 12-19; **(b) and (c) opened on your 05:07 pick "(b) or (c)"**, read as both, (b) first: **confirm the reading** (else (s3i) is stopped before its arms). Full text: `state_log.md` "Moved 2026-12-19 16:00".
- 252 decided by you 12-20 05:07: **(a)**, don't re-ask (`state_log.md` "Decided 2026-12-20 05:07").
- 254. **X19c's freeze** (`design-X19c.md`, proposed 12-20; undo the turn by a span-projection replacement; D1–D6, ≈ 1.5 GPU-h). **Recommend D1 (a), D2 (c), D3 (a), D4 (a), D5 (c), D6 as written.** Full text: `state_log.md` "Blocked 253–254, 2026-12-20".
- 253. **Confirm the five 12-20 freezes** (s3w, X19h″, M1af, M1ag, s3i; frozen on your opening, before any output). Full text: same section.
- 232 confirmed (15:46): `state_log.md` "Blocked 232, moved 2026-12-17".

## Open PRs and branches

#483–#489 open; `claude/x19h2-1220` is #490 (carries #483–#489). **`claude/spec-1220`** (`Mets-work`, the 12-20 10:35 session; same tree as #490 plus the spectrum beside) stacks on it, so its PR carries all: **merge only the newest**. CodeRabbit skips PRs over 100 files (#488, #489; stand-in local reviews recorded on them). **Do not switch `Mets-work`'s branch while the GPU chain runs** (every queue runs from that tree). Worktrees on disk: `Mets-work`, `Mets-docs`. Merged branches deletable (yours): list in `state_log.md` 2026-12-09 21:55. `./scripts/status.sh` prints CI, smoke and PRs.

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

- **`../Mets-work` holds `claude/x19g2-1219`**; `x19g2.py` hashes its pass into its records (`meas`); `s4p_u3.py`, `x21f.py`, `x21e.py` hash themselves into their records: an edit stales them. Never edit `c8ps3[pqrtu]_train.py`, `c8pforeign_train.py` or `c8ps3t.py` (hashes in `meta.json`, `wrapper.json` and the read; `c8ps3t.py` was last amended before any record, 243 (c)). A runner that hashes its own source per record (`x19*.py`, `c10_*.py`, `s2.py`) freezes that file until it exits (LESSONS 3, 12-16). Check a queue with `pgrep -f '^bash ./queue_u2'` (anchored: LESSONS 2).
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
