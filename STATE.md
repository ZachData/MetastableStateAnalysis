# STATE — read this first, and only this, to start

**Last updated:** 2026-12-31 11:00 (stage C at α = 1 read "against H-T, T blind to lr × 0.9"; X19t5 and the 160m arm still training). **Overwrite this line.**

Metastable clustering of tokens in transformer residual streams (Geshkovski et al.'s particle picture), on Pythia
checkpoints, with pre-registered predictions (`claims/registry.json`). One researcher + Claude. Tier 1 = exploratory.

## Now

| | |
|---|---|
| Running, GPU | **X19d at 160m**: `A0`, `Pi` done; `PiR` stopped at the 12-30 20:19 suspend (step 190), resumed 12-31 04:57 from 186 (loss at 188 equal to the first pass's); step 500 of 2000 at 10:54, ≈ 66 s a step, ≈ 28 h to its read. Restart after a stop: `bash data/trackC/x19d/m160_run/resume.sh` |
| Running, CPU | **X19t5**, the toy at decay 1.0 to 9216 (`design-X19t5.md`, frozen; `data/trackC/x19t/t5_run`); step 5376 at 10:53, ends with its `read` |
| Done 12-31 | **X22 stage C at α = 1: "against H-T, T blind to lr × 0.9"**; the repulsive heads stay repulsive to 1024 at the same final loss (`status-C.md`); the C8′ readers' input sets (four re-reads, every value equal; pins kept); lint rule 21 `carried-pointer`; X19e's proposed P-OV3 bar; X22-P proposed (`status-C.md`, `design-X19e.md`, `design-X22-P.md`) |
| Next, Claude | X19t5's page when its `read` lands; when the 160m `read` ends, `python -m trackC_writeup.x19d_subst arm --arm A0` (`Pi`, `PiR`), then `… read`; the 160m page |

## Blocked on the user

- B4 (particles to function), a proposed design, not frozen: open it, its budget, readout and bar. `trackB_circuit/design-B4.md`.
- X19e, OV-turn predictions on CRFM GPT-2, drafted: register or not, and which. P-OV3's bar, proposed 12-31: a tenth of the fall (recommended) or 0.05; 10 of 10 on 160m, 0 of 10 on 410m (which has not begun to recover at the token-matched end). `trackC_writeup/design-X19e.md` "Choices that are yours".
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
