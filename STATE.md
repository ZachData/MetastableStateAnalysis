# STATE — read this first, and only this, to start

**Last updated:** 2026-12-29 12:10 (cut to what is live; the queue is `docs/EXTENDED_STATE.md`). **Overwrite this line.**

Metastable clustering of tokens in transformer residual streams (Geshkovski et al.'s particle picture), on Pythia
checkpoints, with pre-registered predictions (`claims/registry.json`). One researcher + Claude. Tier 1 = exploratory.

## Now

| | |
|---|---|
| Running | **X19d at 160m** (holds the GPU), from 12-29 11:21: `Pi` from ≈ step 868 of 2000, then `PiR` (≈ 64 s an update: ≈ 20 h, then ≈ 36 h). **Before a driver change or reboot:** `kill -- -$(cat data/trackC/x19d/m160_run/launcher.pid)`; after, `bash data/trackC/x19d/m160_run/resume.sh` (loses ≤ 25 updates) |
| Next, Claude | Make the early-steps released-weight test ready (`EXTENDED_STATE` X22-test; CPU). When the chain's `read` ends: `python -m trackC_writeup.x19d_subst arm --arm A0` (`Pi`, `PiR`), then `… read`; write the 160m page |

## Blocked on the user

- Merge #496.
- The paper's §6: "(a) lower than its controls at none of five steps" rests on the control draw at step 2000 (`status-C.md` "The 12-28 audit").
- Older decisions and what to open next: `docs/EXTENDED_STATE.md` (§5 and §1–§3).

## Open PRs and branches

**One PR: #496** (`claude/x19t-1227`, pushed from the local branch `claude/x19d-1223`). Nightly smoke is red on `main`; the same smoke passes on #496.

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
