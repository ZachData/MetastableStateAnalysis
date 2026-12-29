# STATE — read this first, and only this, to start

**Last updated:** 2026-12-29 13:12 (eight-hour run beside the 160m chain; the queue is `docs/EXTENDED_STATE.md`). **Overwrite this line.**

Metastable clustering of tokens in transformer residual streams (Geshkovski et al.'s particle picture), on Pythia
checkpoints, with pre-registered predictions (`claims/registry.json`). One researcher + Claude. Tier 1 = exploratory.

## Now

| | |
|---|---|
| Running | **X19d at 160m** (holds the GPU), from 12-29 11:21: `Pi` from ≈ step 868 of 2000, then `PiR` (≈ 66 s an update: ≈ 21 h, then ≈ 37 h). **Before a driver change or reboot:** `kill -- -$(cat data/trackC/x19d/m160_run/launcher.pid)`; after, `bash data/trackC/x19d/m160_run/resume.sh` (loses ≤ 25 updates) |
| Running (CPU, detached) | the near-duplicate scan (`data/library/l3_run/`, then `data/library/l3/2026-12-29/reading.json`); the toy's two leftovers (`data/trackC/x19t/t3_run/`, `trackC_writeup/design-X19t3.md`) |
| Next, Claude | read both; then the status pages and queue rows (`docs/state_log.md`, the eight-hour picks). When the chain's `read` ends: `python -m trackC_writeup.x19d_subst arm --arm A0` (`Pi`, `PiR`), then `… read`; write the 160m page |

## Blocked on the user

- Older decisions, nine of them, and the paper's §6 sentence (three wordings): `docs/decisions_2026-12-29.md`.
- Stage C of init/transport: `docs/stageC_draft.md` (recommends closing it without training).
- What to open next: `docs/EXTENDED_STATE.md` §1–§3.

## Open PRs and branches

**One PR: from `claude/x22-test`** (the early-steps released test and the eight-hour run). #496 is merged. Nightly smoke was red on `main` before that merge.

## Where things stand

- What the project has established, one page: https://claude.ai/artifact/LKAUFY9veHpAu3NAL3QPwb
- Queue: `docs/EXTENDED_STATE.md` (older result pages in its §4). Plan: `docs/ROADMAP.md`. History: `docs/state_log.md`.

## Machine

`/run/media/system/WDS_500`: conda `mets` (`miniforge3/envs/mets/bin/python`); an RTX 3080 the scripts hide
(`CUDA_VISIBLE_DEVICES=""`), used for forward passes and torch sweeps (`docs/compute_profile.md`). Env:
`HF_HOME=<main>/data/hf HF_HUB_OFFLINE=1 HF_HUB_DISABLE_XET=1 METS_RESULTS_DIR=<main>/data/phase12`. Storage:
`Mets_hdd_storage` (≤ 80 % full), `HDD_1TB/mets_data`. pdfLaTeX `~/.local/bin/pdflatex`.

## Hazards (history: `LESSONS.md`)

- **Until the 160m chain ends:** do not edit `x19d160.py`, `x19d_train.py`, `c4_train.py`, `x13f.py` (a resume refuses), and do not switch branches. **Until the substitute readouts are read on the arms:** nor `x19d_subst.py` or its `DEPENDS`.
- These hash code into records; an edit stales them: `x19*.py`, `c10_*.py`, `s2.py`, `s4p_u3.py`, `x21e.py`, `x21f.py`, and never edit `c8ps3[pqrtu]_train.py`, `c8pforeign_train.py`, `c8ps3t.py`.
- "The repulsive phase" is two measurements (token-level, weight-level): say which.
- `git fetch` and recheck HEAD before every commit. Push with the default SSH key; never set `GIT_SSH_COMMAND`.
- PRs target `main`; after merging main into a branch run `python scripts/merge_drops.py`; resolve conflicts locally.
- `./scripts/check.sh && git commit`, never `;`. A headless `/challenge-pr` exiting 0 may have posted nothing.
- A module under mutation testing: after an edit re-run mutmut, never paste a hash. `results/p2d_pilot` is quarantined.
