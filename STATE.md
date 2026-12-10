# STATE — read this first, and only this, to start

**Last updated:** 2026-12-09 21:55 (docs only: **C10** added as the next unit; (s3v) still paused. **Overwrite this line.**)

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
| Active | **C8′ (s3v), paused 2026-12-09 19:28** (226 (e); `design-C8ps3v.md`, pushed before output). T288_3 done; **XA_3 stopped at 320 of 352** (resume.pt at 320, log equal). **Resume:** in `../Mets-work` on `claude/c8-1209c`, `Mets_hdd_storage/c8p/s3v_train.sh XA_3 XA0_3 XB_3 XB0_3` (≈ 2.4 GPU-h; XA_3 resumes), then `s3v_records.sh` (records + `c8ps3v read`), then close-out. **At 21:48 the GPU was 99 % busy with three `vibevoice`-env processes (≈ 2.5 GB each), not Mets: check `nvidia-smi` before resuming.** **S4′**: waits for 224 |
| Next (your pick, 2026-12-09) | **C10, what turns the heads' operator repulsive** (ROADMAP §8 C10; Blocked 230; weights only). "The repulsive phase" is two measurements: the token-level break/transient (what C4, C6, C8′ dated on 70m) and the weight-level operator turn (410m: 62 % of heads exactly repulsive at 1000). **No run ties warmup to the second**; on 70m A0's median share only dips 0.514 → 0.40 (1.6 σ, C9 U2b) |
| Last closed | **C8′ (s1′i), 2026-12-09**: the 5→6 switch replicates on order 3; (s2⁹) (`docs/state_log.md` "STATE.md slimmed 2026-12-09 21:55") |
| Paused / closed | 1d paused; 1e, Phase 10, Tracks N, T, S closed (`docs/state_log.md`) |

## Blocked on the user

*Open items only, one line each; full texts in `docs/state_log.md` (decided items, and the pre-rewrite copy). Numbers stay stable.*

- 2. P-I1's 12 prompts (`tools/run/behavioural.py` refuses them until you decide). **P-I5 on `L0H3`** (`p7_motifs/draft-P-I5-L0H3.md`): (a)–(c) there. **Recommend (c).**
- 5. **Still open:** whether `model` fits Pythia before P6-R4 runs (`docs/PHASE_REVIEW.md` Parked 6).
- 6. **Still open:** which runs P-T1 / P-M1 are scored on; the 10 `data/analysis/` scripts' default tree.
- 7. Which rung for P-I7 and the first Phase 8 registration (`status-8.md` card); **P-ST1**'s options (a)–(c): `docs/state_log.md` "Blocked 7, moved 2026-12-09". **Recommend (a)** (drop it from this decision).
- 9. P-S1's matched-k rule (`docs/PHASE_SYNTHESIS.md` §3.2); CLAIM-C's scorer: pin or recalibrate.
- 11, 19. 1d: unit 2's trained readings, whether the next unit reads L0, (b)'s specificity (`status-1d.md`).
- 12. **Still open:** you post the HDBSCAN reports (`docs/upstream/hdbscan_ties.md`).
- 40. 10.3: dropped from Phase 10, or run after it (F14 keeps both).
- 78. Whether H0-RESIST implies P-A5's h0 (`claims/CLAIMS.md` H-RESIST (i)).
- 158, 163–165. §7's second C4 paragraph; training symmetry 163 (b′), (c), (d).
- 215. **Still yours:** the Overleaf zip into the main tree (`state_log.md`, 2026-12-09 21:55).
- 210. (b) re-read P-I1 at K = 50, open; 210 (a)'s slices may reopen (212): yours; **recommend: leave dropped.**
- 216. **A tie-refused run and the ledger** (#449): options (a)–(c) in `state_log.md`. **Recommend (b).**
- 220–223. *(Taken on your "keep working"; `docs/state_log.md`.)*
- 224. **S4′'s freeze, D1–D7** (`design-S4p.md` "Decisions"; 12 runs, ≈ 16 GPU-h, ≈ 60 GB). **Recommend D1–D4 (a), D5 (b), D6–D7 (a).** **(i) passes only at 8.84, not the drafted 8.52**, yours (#466; `status-S.md` "S4′ unit 1a").
- 225. **Do C8′ (o′), (o″), (n2) move the paper's "timing or age"?** (a) keep it; (b) "timing" relative to the restart (options, evidence: `docs/state_log.md` "Blocked 225", both entries). **Recommend (b), revised.**
- 226. **After (s1), (s2):** options (a)–(e) in `docs/state_log.md` (2026-12-09 21:55). **Recommend (b)** once 224 is frozen, else (e).
- 227. **(s1′e)'s label** (#475 review): (a) keep it, sign 11/11 and gap 0.45 beside; (b) "partly" (4 replicates ≤ 0.012 from the bar). **Recommend (a).**
- 228. **Patch BKd158w6b_R?** w6's re-run: S 1.45, in the gate as written (w6 1.63; run noise −0.18). (a) Patch it, R_size as frozen (≈ 2.3 GPU-h; only "the dose's" clean, #476 review 3). (b) Leave dose vs size open. **Recommend (a).**
- 229. **Extend (s1′i) by w6_3's re-run?** (≈ 50 GPU-min; order 3's run noise; stopped as over budget, #477 review 3; `status-C.md`). **Recommend yes.** *(Your "finish what is in state" is not a yes by number: say so; they run after (s3v).)*
- 230. **C10's freeze** (yours, a design freeze). Statistic: depth d = 0.5 − min over steps of the median head's attractive share (`head_spectrum`), and the minimum's step; beside it the exactly-0 share. Cells: ROADMAP §8 C10. Leans: (L1) d < 0.3 on every 70m run; (L2) d > 0.4 on all ten 410m seeds; (L3) on 70m the minimum's date moves with the schedule as the break's does. Full text: ROADMAP §8 C10. **Recommend: freeze as written.**
- 116″. **Figure 13's panel is not E2** (#453 review 1): keep, or draw E2's per block?
- **`check.sh | tail` committed red, 4th time** (`LESSONS.md` 8): **recommend** a refusing `PreToolUse` hook. Yours.
- Hook digest (#424) prints part of STATE even when it fits: **recommend** printing it whole (`scripts/hooks/state_digest.py`). Yours.

## Open PRs and branches

#477 merged. No PR open; branch `claude/c8-1209c` ((s3v), pushed, PR at its close). Merged branches deletable (yours): list in `state_log.md` 2026-12-09 21:55. `./scripts/status.sh` prints CI, smoke and PRs.

## Where things stand (one line each)

- Roadmap: `docs/ROADMAP.md` (Tracks A / B / C, §8 Track C candidates incl. C10, §10 decisions).
- Overview page (the warmup thread; 12-09: stages on one axis, the OV turn against the break): https://claude.ai/artifact/TA1LKXPqxiK8aBTPTYazuJ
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
