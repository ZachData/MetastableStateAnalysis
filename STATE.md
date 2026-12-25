# STATE — read this first, and only this, to start

**Last updated:** 2026-12-24 21:00 (160m chain restarted 20:30 after a resume that did not fit the card; resume now verified; #494's second challenge answered). **Overwrite this line.**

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
| Active | **X19d at 160m, running since 12-24 20:30** (`design-X19d.md` "The 160m run" and amendments; gates pass; resume verified at step 8): A0 (ends ≈ 12-26 08:00), `Pi` (≈ 12-27 19:00), `PiR` (≈ 12-29 06:00). It holds the GPU. **Resume after a reboot:** `bash data/trackC/x19d/m160_run/resume.sh` (≈ 10 min of gates, then from `resume.pt`, ≤ 25 updates lost). **To stop before `PiR`** (260): once `m160_run/exit.log` shows stage 7, kill the process group of `m160_run/launcher.pid`, then `python -m trackC_writeup.x19d160 read --without PiR`. Yours, 12-24 17:35 (`state_log.md`) |
| Done 12-24 | **X19c′: refused at its gate** (a uniform repulsive shrink beats the flip's own direction at low dose). **X19h‴: "single cells"** on seed 0 at step 2000; seed 1 not read. **C1: no cluster definition here passes both a planted positive and its nulls.** **X16: Q10** (§16). 70m pilot: all four bars pass (`status-C.md`) |
| Read 12-21 | **X19c** (frozen by you 12-20, 254): **refused at its gate**: a repulsive projection on a *random* span of the same rank and strength returns 0.84–0.86 of the flip's NLL, beyond the planted half-undo (0.79), so "partly" cannot be read. As computed without the gate, "replaced" (the data's top-50 span returns **0.915**, beyond all nulls); but the nulls share ≈ 39 % of that span; at k = 10 the span beats every null (0.41 against ≤ 0.28); the attractive sign **−0.23**. **At k = 50 the sign carries most of the return; the span shows at k = 10** (258; #493 challenge answered). Per layer (scored, G): L10 "not replaced", L11 "partly", four refused. `status-C.md` "X19c on one page" |
| Next | Check the arms daily (`m160_run/exit.log`; A0 past step 500 with a loss near the released curve). At the end: `x19d160 read` is the chain's last stage; write the 160m page |
| Paused / closed | 1d paused; 1e, Phase 10, Tracks N, T, S closed (`docs/state_log.md`) |

## Blocked on the user

*Open items only, one line each; full texts in `docs/state_log.md` (decided items, and the pre-rewrite copy). Numbers stay stable.*

- 2, 5, 6, 7, 9, 11, 12, 19, 40, 78, 158, 163–165, 215, 220–223, 226: older, still yours; moved to `docs/EXTENDED_STATE.md` §5 on 12-12.
- 231, 232, 234–237, 240–257 decided by you (12-17 to 12-20; 256, 257 (a) at 20:35): `state_log.md` "Blocked pointers, moved 2026-12-20 14:15", "Decided 2026-12-20 16:15", "Decided 2026-12-20 20:35".
- 260. **160m's sham arm (`PiR`) leaves repulsion open**, so it cannot say a cost is the sign's (`/challenge-pr` on #494). Keep it / replace it with a rank cap / drop it for a second control. It runs third, from ≈ 12-27 19:00.
- 261. **What loss difference at 160m would matter to you?** The bar (released seeds' range) was about 4× the gap on 70m.
- 258, 259 decided 12-24 (`state_log.md` "Decided 2026-12-24 05:03", "… 17:35").
- Merge **#494** (the only open PR; it carries #483–#493 and this session). Pull `main` in `Mets` only after the 160m chain ends.

## Open PRs and branches

**One PR: #494**, everything since #482 (#483–#493 closed 12-23 as folded in; their reviews stay on them). Pushed from `claude/x19d-1223` (checked out in `Mets`) to #494's branch `claude/c8pd-1223`. CodeRabbit skips PRs over 100 files. **One folder, `Mets`**; do not switch its branch while a run executes from it. Merged branches deletable (yours): list in `state_log.md` 2026-12-09 21:55. `./scripts/status.sh` prints CI, smoke and PRs.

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

Local box, `/run/media/system/WDS_500`: conda `mets` (`miniforge3/envs/mets/bin/python`); an RTX 3080 the scripts hide (`CUDA_VISIBLE_DEVICES=""`), used for new forward passes and torch sweeps (`docs/compute_profile.md` "The GPU"). Env: `HF_HOME=<main>/data/hf HF_HUB_OFFLINE=1 HF_HUB_DISABLE_XET=1 METS_RESULTS_DIR=<main>/data/phase12`. Storage: `Mets_hdd_storage` (→ `SSUNG_1TB`; ≤ 80 % full by `df`, yours 12-08), `HDD_1TB/mets_data`. pdfLaTeX `~/.local/bin/pdflatex`.

## Hazards (history: `LESSONS.md`)

- **Until the 160m chain ends, do not edit** `x19d160.py`, `x19d_train.py`, `c4_train.py` or `x13f.py` (their hashes are in its records and resume states; a resume refuses), and do not switch branches.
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
