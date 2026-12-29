# STATE — read this first, and only this, to start

**Last updated:** 2026-12-29 10:50 (160m chain stopped on your word 12-28; early steps in #496). **Overwrite this line.**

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
| Running | **Nothing.** You said "stop all computations" (12-28 ≈ 21:40). **X19d at 160m**: `A0` done, `Pi` stopped, resumable at step 868 of 2000. **Restart only on your word:** `bash data/trackC/x19d/m160_run/resume.sh` (≈ 64 s an update in the last log: `Pi` ≈ 20 h more, then `PiR` ≈ 36 h) |
| Done 12-28 | Your four CPU picks (`state_log.md` "Decided 2026-12-28 05:23"), tier 1. **X22 stages A and B closed** (`status-C.md` "X22 closed"): the released inits' falls are compatible with the init law (whose rate is a finite-width effect); the step-8 removal of falls is in the output matrices' rank-one changes (last step post hoc); trained seeds end no closer to each other than inits on any weight invariant (X8, "mixed"). **X19t′** (`status-C.md` "X19t′ on one page"): on real text the toy's turned last layer costs less to remove than earlier heads; it also turns where attention ends up useless; without word order an informative bag prevents the bulk turn. **X13 (d) Parked:** F and A0 show no later run. **Audit** (`status-C.md` "The 12-28 audit"): seventeen stated results rebuilt or recounted by separate code, X22's three among them; all agree but one count (C10 U4's mirror at 1000, 4 layers against 2: draw noise), and X22 stage A's "as the law" is not re-tested (my comparison was too weak to see 1.1×). **The paper's §6 "(a) lower than its controls at none of five steps" depends on the control draw at 2000** (a tie in the record, "lower" on 40 new draws, 1 of 80 as low; wording yours); two overstatements found (the findings page's "the attractive part does not"; phase 1b's "every layer in one half-space" counted a fallback that cannot fail at layer 0, steps 0–512) |
| Before | 12-27 (X19t, X22 step 0, substitute readouts, X16, X13w): `status-C.md` pages and `state_log.md` "STATE rows moved 2026-12-28" |
| Next | **Yours:** whether the 160m chain restarts; the paper's §6 sentence (`status-C.md` audit, the S2 controls row); X7 (training) and stage C of X22; what is next (`docs/EXTENDED_STATE.md`). When the chain's `read` has ended: `python -m trackC_writeup.x19d_subst arm --arm A0` (`Pi`, `PiR`), then `… read` (CPU, minutes); write the 160m page |
| Paused / closed | 1d paused; 1e, Phase 10, Tracks N, T, S closed (`docs/state_log.md`) |

## Blocked on the user

*Open items only, one line each; full texts in `docs/state_log.md` (decided items, and the pre-rewrite copy). Numbers stay stable.*

- 2, 5, 6, 7, 9, 11, 12, 19, 40, 78, 158, 163–165, 215, 220–223, 226: older, still yours; moved to `docs/EXTENDED_STATE.md` §5 on 12-12.
- 231, 232, 234–237, 240–257 decided by you (12-17 to 12-20; 256, 257 (a) at 20:35): `state_log.md` "Blocked pointers, moved 2026-12-20 14:15", "Decided 2026-12-20 16:15", "Decided 2026-12-20 20:35".
- 258–261 decided (`state_log.md` "Decided 2026-12-24 05:03", "… 17:35", "Decided 2026-12-27 05:12": keep `PiR`; the 0.035 bar is the loss size that matters).

## Open PRs and branches

**One PR: #496** (`claude/x19t-1227`, pushed from the local branch `claude/x19d-1223`). #495 merged 12-27. It now holds the cloud session's early-steps commits (merged 12-29). Nothing is stranded on an unmerged branch (checked 12-27: `s3f-1212`, `s4u2-1210`, `x3g-design-proposed` are superseded on main). Deletable branches (yours): `state_log.md` "Consolidation 2026-12-27". `./scripts/status.sh` prints CI, smoke and PRs.

## Where things stand (one line each)

- Early training steps (12-28, cloud, tier 1, simulation only): `docs/EARLY_STEPS.md`. Yours: its released-weight test, after the 160m chain; **not ready** (`EARLY_STEPS.md` §8).
- Queue beyond this week, uncapped: `docs/EXTENDED_STATE.md`. Plan and why: `docs/ROADMAP.md` (Tracks A / B / C, §8 candidates, §10 decisions).
- What the project has established, one page (12-28): https://claude.ai/artifact/LKAUFY9veHpAu3NAL3QPwb
- 12-28's CPU units (X19t′, X22, the audit), one page: https://claude.ai/artifact/1qkA3ugLFSYzARNPcMZqoH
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

- **Until the 160m chain ends, do not edit** `x19d160.py`, `x19d_train.py`, `c4_train.py` or `x13f.py` (their hashes are in its records and resume states; a resume refuses), and do not switch branches while it runs. **Until the substitute readouts are read on the arms**, nor `x19d_subst.py` or the files in its `DEPENDS`.
- `x19g2.py` hashes its pass into its records (`meas`); `s4p_u3.py`, `x21f.py`, `x21e.py` hash themselves into their records: an edit stales them. Never edit `c8ps3[pqrtu]_train.py`, `c8pforeign_train.py` or `c8ps3t.py` (hashes in `meta.json`, `wrapper.json` and the read; `c8ps3t.py` was last amended before any record, 243 (c)). A runner that hashes its own source per record (`x19*.py`, `c10_*.py`, `s2.py`) freezes that file until it exits (LESSONS 3, 12-16). Check a queue with `pgrep -f '^bash ./queue_u2'` (anchored: LESSONS 2).
- The hook prints the newest STATE, unmerged branches included (12-23), and says `DIVERGED STATE` when another branch's STATE change is not in it (12-29). Start long runs with `scripts/launch.sh`.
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
