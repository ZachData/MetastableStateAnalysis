# STATE — read this first, and only this, to start

**Last updated:** 2026-12-27 21:10 (#495 merged; **all runs stopped on the user's word**, 160m A0 at step 1975; X19t and X22 step 0 read; #496's reviews answered). **Overwrite this line.**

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
| Stopped | **X19d at 160m** (`design-X19d.md` "The 160m run" and amendments): **stopped 12-27 21:06 on your "stop all computations"**, A0 at step 1975 of 2000 (`resume.pt` written 21:06). Nothing runs; the GPU is free. **Resume:** `bash data/trackC/x19d/m160_run/resume.sh` (≈ 10 min of gates). From there at 64 s an update: A0 ≈ 30 min, then `Pi` ≈ 1.5 days, then `PiR` ≈ 1.5 days. X22's re-run (all ten seeds' gates) is also half done: `python -m trackC_writeup.x22_step0 draws`, then `read` |
| Done 12-27 | Your CPU units (`state_log.md` "Decided 2026-12-27 05:12"), all tier 1. **Substitute readouts** frozen and gated (`status-C.md` "X19d's substitute readouts"; arm reads wait). **X16** (`MATH_TRAINING_SYMMETRY.md` §17.1–19.1): QK leaves random first on 70m, OV on 160m / 410m; a head's init shows in its symmetric fraction at 512 and is under the 0.2 bar from 2000; a toy's onset moves 1.87 × with OV's split, 1.25 × with QK's. **X13w** (`status-C.md`): B_P's shared vector is the control's writers, 170–480 × larger; its break comes after that collapse has mostly cleared, so what it does to training is untested. Already done when offered: C10 residuals, Q9's rank half (my error, `LESSONS.md` 1) |
| Read 12-27 | **X19t, the toy** (`status-C.md`): its late layer of repulsive heads needs no momentum and forms on a bigram chain; on independent tokens one positive eigenvalue hides a repulsive rest (Pythia's E2 has no such eigenvalue, checked). It does **not** reproduce Pythia's all-layer turn. **X22 step 0**: the seeds' falls are "as drawn" from the init law, by a count that cannot see a doubled output scale (weak) |
| Done 12-27 pm | Your 15:25 list (`state_log.md` "Decided 2026-12-27 15:25"): literature refresh (`lit-X19t.md`), three stale queue rows, `MATH` §21 (OV's initial imbalance survives the break, gone later), C5's parked falls (basis-aligned from 4000). Your init-and-transport plan merged (`docs/PLAN_INIT_TRANSPORT.md`, `MATH` §20; queued as X22, **not a phase until you say**) |
| Next | Check the arms daily (`m160_run/exit.log`). When the chain's `read` ends: `python -m trackC_writeup.x19d_subst arm --arm A0` (`Pi`, `PiR`), then `… read` (CPU, minutes); write the 160m page. Then the next pick is yours (`docs/EXTENDED_STATE.md`) |
| Paused / closed | 1d paused; 1e, Phase 10, Tracks N, T, S closed (`docs/state_log.md`) |

## Blocked on the user

*Open items only, one line each; full texts in `docs/state_log.md` (decided items, and the pre-rewrite copy). Numbers stay stable.*

- 2, 5, 6, 7, 9, 11, 12, 19, 40, 78, 158, 163–165, 215, 220–223, 226: older, still yours; moved to `docs/EXTENDED_STATE.md` §5 on 12-12.
- 231, 232, 234–237, 240–257 decided by you (12-17 to 12-20; 256, 257 (a) at 20:35): `state_log.md` "Blocked pointers, moved 2026-12-20 14:15", "Decided 2026-12-20 16:15", "Decided 2026-12-20 20:35".
- 258–261 decided (`state_log.md` "Decided 2026-12-24 05:03", "… 17:35", "Decided 2026-12-27 05:12": keep `PiR`; the 0.035 bar is the loss size that matters).

## Open PRs and branches

**One PR: #496** (`claude/x19t-1227`, pushed from the local branch `claude/x19d-1223`). #495 merged 12-27. **Pull or switch only after the 160m chain ends** (the run imports from this tree). Nothing is stranded on an unmerged branch (checked 12-27: `s3f-1212`, `s4u2-1210`, `x3g-design-proposed` are superseded on main). Deletable branches (yours): `state_log.md` "Consolidation 2026-12-27". `./scripts/status.sh` prints CI, smoke and PRs.

## Where things stand (one line each)

- Queue beyond this week, uncapped: `docs/EXTENDED_STATE.md`. Plan and why: `docs/ROADMAP.md` (Tracks A / B / C, §8 candidates, §10 decisions).
- What the project has established, one page (12-27): https://claude.ai/artifact/LKAUFY9veHpAu3NAL3QPwb
- Pages: X19 and X19′, C8′ below; older ones (overview, repulsive phases, C5 chain, prompt library, C10 U3) in `docs/EXTENDED_STATE.md` §4.
- 12-27's CPU units (X16 §17–19, X13w, X19d's readouts), one page: https://claude.ai/artifact/VvaYhvmFBs2x6Wecyyu3w7
- X19, the OV turn (12-16): https://claude.ai/artifact/1uAPhjkM7s2yKEETgzNaQn; X19′ (12-17): https://claude.ai/artifact/RB3GMZ5xdM4jro1QantU2M
- X19g″ and X19h, the IOI floor inside the OV turn (12-19): https://claude.ai/artifact/5Xq7k6zewBK8ndJfdpbwrM
- C8′ (c), early sharpness: plain-words explainer, top-12 spectrum, head map, PCA / t-SNE / UMAP (12-20): https://claude.ai/artifact/LYURYBvERpXmMmRb5NL3oJ
- Registry: 52 entries; one adjudication (P-A5); P-SCH1–12 scored in their notes (5 held, 7 failed); `claims/EVALUABILITY.md`; CLAIM-C withdrawn 2026-11-01.
- Mutation testing: scores and reasons in `docs/state_log.md` "Mutation testing, per module" and the slimming entry of 2026-12-09.
- Cards `docs/PHASES.md`; literature `docs/lit_ledger.md`; cost `docs/cost_log.md`.
- `results/p2d_pilot` (main tree) is quarantined: do not open.

## Machine

Local box, `/run/media/system/WDS_500`: conda `mets` (`miniforge3/envs/mets/bin/python`); an RTX 3080 the scripts hide (`CUDA_VISIBLE_DEVICES=""`), used for new forward passes and torch sweeps (`docs/compute_profile.md` "The GPU"). Env: `HF_HOME=<main>/data/hf HF_HUB_OFFLINE=1 HF_HUB_DISABLE_XET=1 METS_RESULTS_DIR=<main>/data/phase12`. Storage: `Mets_hdd_storage` (→ `SSUNG_1TB`; ≤ 80 % full by `df`, yours 12-08), `HDD_1TB/mets_data`. pdfLaTeX `~/.local/bin/pdflatex`.

## Hazards (history: `LESSONS.md`)

- **Until the 160m chain ends, do not edit** `x19d160.py`, `x19d_train.py`, `c4_train.py` or `x13f.py` (their hashes are in its records and resume states; a resume refuses), and do not switch branches. **Until the substitute readouts are read on the arms**, nor `x19d_subst.py` or the files in its `DEPENDS`.
- `x19g2.py` hashes its pass into its records (`meas`); `s4p_u3.py`, `x21f.py`, `x21e.py` hash themselves into their records: an edit stales them. Never edit `c8ps3[pqrtu]_train.py`, `c8pforeign_train.py` or `c8ps3t.py` (hashes in `meta.json`, `wrapper.json` and the read; `c8ps3t.py` was last amended before any record, 243 (c)). A runner that hashes its own source per record (`x19*.py`, `c10_*.py`, `s2.py`) freezes that file until it exits (LESSONS 3, 12-16). Check a queue with `pgrep -f '^bash ./queue_u2'` (anchored: LESSONS 2).
- The hook prints the newest STATE, unmerged branches included (12-23). Start long runs with `scripts/launch.sh`.
- "The repulsive phase" is two measurements (token-level, weight-level): say which.
- `git fetch` and recheck HEAD before every commit. Push with the default SSH key; never set `GIT_SSH_COMMAND`.
- PRs target `main`; confirm a merge with `git merge-base --is-ancestor <tip> origin/main`; after merging main into a branch run `python scripts/merge_drops.py`; resolve conflicts locally, never in GitHub's editor.
- Open the first output and check it is populated before a batch; check the tree before trusting a doc.
- `./scripts/check.sh && git commit`, never `;`. A headless `/challenge-pr` exiting 0 may have posted nothing.
- An edit to a module under mutation testing can stale an accepted reason: re-run mutmut, never paste a hash.

## Map (open only what the task needs)

Phases → `INDEX.md`; detail and re-runs → `<phase>/status-N.md`; history → `PROJECT.md` via
`docs/index/PROJECT.idx.md`; rules' reasons → `LESSONS.md`; STATE's old text → `docs/state_log.md`
(grep, never read whole); records → `core/records.write_record`, trainers → `core/train_guard.py`.
