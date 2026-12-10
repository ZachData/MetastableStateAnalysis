# STATE — read this first, and only this, to start

**Last updated:** 2026-12-10 06:58 (your "at least 6hrs" from 05:04: decisions applied, C10 U1 closed, #478's reviews answered, GPU queue running, S4′'s Tu2 queued behind it. **Overwrite this line.**)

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
| Active | GPU queue `Mets_hdd_storage/c8p/queue_1210.sh` (log `queue_1210.log`): (s3v) done 07:46; 229 done 08:35 (S 1.18 against 1.03, +0.15 [0.08, 0.22]; run noise ≈ 11–14 % on both orders; `status-C.md` (s1′i) "229, the re-run"); 228 done 10:17 (R_size "not separated": dose 2, size 4, between 3, neither 2 of 11; on the 7 thick groups dose 0; `status-C.md` (s1′h) "228, the patching"). Queue done. **S4′ U1** (224 frozen; 226 (b) as recommended): `Mets_hdd_storage/s4p/queue_tu2.sh`, started after the queue, trains Tu2 seed 0 (40k steps, ≈ 53 min) and reads known answer (iv) (`s4p_known4.py`, calibrated on R2: 14146) |
| Next | C10's next step, Blocked 231; S4′ U1 (GPU, after the queue) |
| Last closed | **C8′ (s3v), 2026-12-10: R_v "both needed", not robust**: Adam's state swapped between 256 and 288, weights kept: the early excess (S 5.00) gives 0.46 under 288's state and 0.18 with 256's state on 288's weights; pairing vs any-mismatch not separated (`status-C.md` "C8′ (s3v) on one page", PROJECT §3.125). **C10 U1** same day: L1, L2 hold, L3 unread (§3.124) |
| Paused / closed | 1d paused; 1e, Phase 10, Tracks N, T, S closed (`docs/state_log.md`) |

## Blocked on the user

*Open items only, one line each; full texts in `docs/state_log.md` (decided items, and the pre-rewrite copy). Numbers stay stable.*

- 2. P-I1's 12 prompts (`tools/run/behavioural.py` refuses them until you decide). *(P-I5 on `L0H3`: (c) none, yours 12-10.)*
- 5. **Still open:** whether `model` fits Pythia before P6-R4 runs (`docs/PHASE_REVIEW.md` Parked 6).
- 6. **Still open:** which runs P-T1 / P-M1 are scored on; the 10 `data/analysis/` scripts' default tree.
- 7. Which rung for P-I7 and the first Phase 8 registration (`status-8.md` card). *(P-ST1: (a) dropped, yours 12-10.)*
- 9. P-S1's matched-k rule (`docs/PHASE_SYNTHESIS.md` §3.2); CLAIM-C's scorer: pin or recalibrate.
- 11, 19. 1d: unit 2's trained readings, whether the next unit reads L0, (b)'s specificity (`status-1d.md`).
- 12. **Still open:** you post the HDBSCAN reports (`docs/upstream/hdbscan_ties.md`).
- 40. 10.3: dropped from Phase 10, or run after it (F14 keeps both).
- 78. Whether H0-RESIST implies P-A5's h0 (`claims/CLAIMS.md` H-RESIST (i)).
- 158, 163–165. §7's second C4 paragraph; training symmetry 163 (b′), (c), (d).
- 215. **Still yours:** the Overleaf zip into the main tree (`state_log.md`, 2026-12-09 21:55).
- 220–223. *(Taken on your "keep working"; `docs/state_log.md`.)*
- 226. *(224 frozen 12-10, so (b), S4′'s runs, by its own recommendation; say if not.)*
- 231. **C10 after U1:** (a) the late reversal past 0.5 (description, CPU minutes); (b) L3 under another readability rule (post hoc; a paired bootstrap, #478 review 3); (c) design the OV-patching unit (the turn's function); (d) no turn without a ramp (F, F′ rise toward attractive where A0, A0′ turn; description). **Recommend (a) and (d), then (c).**
- 232. **After C8′ (s3v)** ("both needed", not robust; post hoc, XA's step is 0.89 of E's and turned ≈ 50°, so the label may read step size, #478 round 2): (d) the direction, a 16-update replay saving per-update states (≈ 15 GPU-min + CPU); (a) a foreign-but-matched control (256's weights with another order's 256 Adam state; 1–2 arms); (b) m against v (2 arms; v differs ≈ 4 % on the MLPs, so likely uninformative); (c) neither. **Recommend (d), then (a).**
- **Decided 2026-12-10 05:15 (yours):** 229 yes; 228 (a); 230 freeze; 224 as recommended, (i) at 8.84; 225 (b) revised; 227 (a); 216 (b); 2 (c); 7 (a); both hooks; 116″ redraw as E2; 210 dropped (`docs/state_log.md` "Decisions taken 2026-12-10").

## Open PRs and branches

#478 (`claude/c8-1209c`): this session's work, open; GPU results ((s3v), 229, 228) are pushed to it as they land. Merged branches deletable (yours): list in `state_log.md` 2026-12-09 21:55. `./scripts/status.sh` prints CI, smoke and PRs.

## Where things stand (one line each)

- Roadmap: `docs/ROADMAP.md` (Tracks A / B / C, §8 Track C candidates incl. C10, §10 decisions).
- Overview page (the warmup thread; 12-09: stages on one axis, the OV turn against the break; 12-10: C10 U1, (s3v)): https://claude.ai/artifact/TA1LKXPqxiK8aBTPTYazuJ
- Registry: 52 entries; one adjudication (P-A5); P-SCH1–12 scored in their notes (5 held, 7 failed); `claims/EVALUABILITY.md`; CLAIM-C withdrawn 2026-11-01.
- Mutation testing: scores and reasons in `docs/state_log.md` "Mutation testing, per module" and the slimming entry of 2026-12-09.
- Cards `docs/PHASES.md`; literature `docs/lit_ledger.md`; cost `docs/cost_log.md`.
- `results/p2d_pilot` (main tree) is quarantined: do not open.

## Machine

Local box, `/run/media/system/WDS_500`: conda `mets` (`miniforge3/envs/mets/bin/python`); an RTX 3080 the scripts hide (`CUDA_VISIBLE_DEVICES=""`), used for new forward passes and torch sweeps (`docs/compute_profile.md` "The GPU"). Env: `HF_HOME=<main>/data/hf HF_HUB_OFFLINE=1 HF_HUB_DISABLE_XET=1 METS_RESULTS_DIR=<main>/data/phase12`, plus `METS_REPO=$PWD METS_DATA=<main>/data` from a worktree. Storage: `Mets_hdd_storage` (→ `SSUNG_1TB`; ≤ 80 % full by `df`, yours 12-08), `HDD_1TB/mets_data`. pdfLaTeX `~/.local/bin/pdflatex`.

## Hazards (history: `LESSONS.md`)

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
