# STATE — read this first, and only this, to start

**Last updated:** 2026-12-30 13:05 (the 160m chain running on your word; the audit done, the toy past 3072 running). **Overwrite this line.**

Metastable clustering of tokens in transformer residual streams (Geshkovski et al.'s particle picture), on Pythia
checkpoints, with pre-registered predictions (`claims/registry.json`). One researcher + Claude. Tier 1 = exploratory.

## Now

| | |
|---|---|
| Running, GPU | **X19d at 160m**, resumed 12-30 04:57 (your "continue the gpu run"): `Pi` at step 1405 of 2000 at 06:03; `Pi` done ≈ 12-30 17:00–18:00, then `PiR` (2000 steps) ≈ 36–40 h more (64.5–73 s a step, slower under CPU load). Restart after a stop: `bash data/trackC/x19d/m160_run/resume.sh` |
| Running, CPU | X19t past 3072 steps (`data/trackC/x22/stagec/arms_run` stages 3–4; step 5376 of 9216 at 13:00, 24 steps a minute since 10:38 with the audit ended, so ≈ 15:45). Done: stage C's toy read "against H-T"; the 12-30 audit, every audited verdict and every dated row of the timeline (n-gram rows too) equal to the record (`status-C.md`) |
| Next, Claude | the two toys' pages; when the 160m `read` ends, `python -m trackC_writeup.x19d_subst arm --arm A0` (`Pi`, `PiR`), then `… read`; write the 160m page |

## Blocked on the user

- B4 (particles to function), a proposed design, not frozen: open it, its budget, readout and bar. `trackB_circuit/design-B4.md`.
- X19e, OV-turn predictions on CRFM GPT-2, drafted: register or not, and which. `trackC_writeup/design-X19e.md`.
- `P6-R4`'s registry note (your edit, `docs/EXTENDED_STATE.md` §5); copy `trackC_writeup/paper/` to Overleaf (§6 wording A is in).

## Open PRs and branches

**One PR: #498, from `claude/chain-stopped-1229`** (the session's work goes on it). #497 and #496 are merged.

## Where things stand

- What the project has established, one page: https://claude.ai/artifact/LKAUFY9veHpAu3NAL3QPwb
- Queue: `docs/EXTENDED_STATE.md` (older result pages in its §4). Plan: `docs/ROADMAP.md`. History: `docs/state_log.md`.

## Machine

`/run/media/system/WDS_500`: conda `mets` (`miniforge3/envs/mets/bin/python`); an RTX 3080 the scripts hide
(`CUDA_VISIBLE_DEVICES=""`), used for forward passes and torch sweeps (`docs/compute_profile.md`). Env:
`HF_HOME=<main>/data/hf HF_HUB_OFFLINE=1 HF_HUB_DISABLE_XET=1 METS_RESULTS_DIR=<main>/data/phase12`. Storage:
`Mets_hdd_storage` (≤ 80 % full), `HDD_1TB/mets_data`. pdfLaTeX `~/.local/bin/pdflatex`.

## Hazards (history: `LESSONS.md`)

- **Until the 160m chain ends, stopped or running:** do not edit `x19d160.py`, `x19d_train.py`, `c4_train.py`, `x13f.py` (a resume refuses), and do not switch branches. **Until the substitute readouts are read on the arms:** nor `x19d_subst.py` or its `DEPENDS`.
- These hash code into records; an edit stales them: `x19*.py`, `c10_*.py`, `s2.py`, `s4p_u3.py`, `x21e.py`, `x21f.py`, and never edit `c8ps3[pqrtu]_train.py`, `c8pforeign_train.py`, `c8ps3t.py`.
- "The repulsive phase" is two measurements (token-level, weight-level): say which.
- `git fetch` and recheck HEAD before every commit. Push with the default SSH key; never set `GIT_SSH_COMMAND`.
- PRs target `main`; after merging main into a branch run `python scripts/merge_drops.py`; resolve conflicts locally.
- `./scripts/check.sh && git commit`, never `;`. A headless `/challenge-pr` exiting 0 may have posted nothing.
- A module under mutation testing: after an edit re-run mutmut, never paste a hash. `results/p2d_pilot` is quarantined.
