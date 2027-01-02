# STATE — read this first, and only this, to start

**Last updated:** 2027-01-01 19:50 (X19e registered, P-OV1–4; the 160m `PiR` arm resumed 05:18, step ≈ 1750 of 2000; B4 opened). **Overwrite this line.**

Metastable clustering of tokens in transformer residual streams (Geshkovski et al.'s particle picture), on Pythia
checkpoints, with pre-registered predictions (`claims/registry.json`). One researcher + Claude. Tier 1 = exploratory.

## Now

| | |
|---|---|
| Running, GPU | **X19d at 160m**: `A0`, `Pi` done; `PiR` stopped at the 12-30 20:19 suspend (step 190), resumed 12-31 04:57 from 186 (loss at 188 equal to the first pass's); stopped 12-31 19:37 on the user's word ("stop all computations") at step 985; **resumed 2027-01-01 05:18**, step 1734 at 19:09, ≈ 66 s a step, its read ≈ 01-02 00:30. Restart after a stop: `bash data/trackC/x19d/m160_run/resume.sh` |
| Running, CPU | **X19e P-OV4's producer** (`x19e_ind produce`, induction on the five CRFM seeds, ≈ 1 h), then `x19e_read read` |
| Done 12-31 | **X19t5: "holds"** (decay 1.0, last layer 0.00 at 9216; at matched loss already more repulsive than decay 0.01; the loss where decay 0.01 turned back is not reached); **X22 stage C at α = 1: "against H-T, T blind to lr × 0.9"**; the repulsive heads stay repulsive to 1024 at the same final loss (`status-C.md`); the C8′ readers' input sets (four re-reads, every value equal; pins kept); lint rule 21 `carried-pointer`; X19e's proposed P-OV3 bar; X22-P proposed (`status-C.md`, `design-X19e.md`, `design-X22-P.md`) |
| Next, Claude | B4 as proposed (opened 01-01 on the user's word: 3 units, attention readout, F1 p ≤ 0.001, nothing registered); X22-tilt, X19t-loss (capped ≈ 6 CPU-h), X16 (the user's picks, `docs/state_log.md` 01-01); when the 160m `read` ends, `python -m trackC_writeup.x19d_subst arm --arm A0` (`Pi`, `PiR`), then `… read`; the 160m page |

## Blocked on the user

- X22-P, stage C on Pythia-70m, proposed 12-31: open or not, option A (≈ 18 GPU-h), B or C, and whether "undone" is the primary reading. `trackC_writeup/design-X22-P.md`.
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
