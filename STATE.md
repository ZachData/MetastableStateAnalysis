# STATE — read this first, and only this, to start

**Last updated:** 2026-12-12 14:30 (your "continue for 6 h": C8′ (s3f) opened, its runs stopped at your shutdown). **Overwrite this line.**)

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
| Active | **C8′ (s3f) open, nothing running** (232 (a) taken on your "continue", recommended; you to confirm): `trackC_writeup/design-C8ps3f.md`, branch `claude/s3f-1212` in `Mets-work`, no PR yet. Done: F256 (A0 rebuilt on another order), its matched-state gate **passed** (Σ√v ratio 1.015, loss diff 0.004), XF_3 trained 256→352. **XF0_3 stopped at update 345 of 352 (resume.pt at 336).** Finish with `Mets_hdd_storage/c8p/s3f_resume.sh` (≈ 5 min training, ≈ 10 min records, then `c8ps3f read`); then the Stop protocol: status-C section, row, PR, `/challenge-pr`. **Do not edit `c8ps3f_train.py`** (its hash is in every run's resume state). Nothing has been read yet |
| Closed 12-11 | **C5 M1** (β question): break at 512 for β 1–5 on seed 0; at β 3.5 no pile dominates a drop (k = 1 ≈ 0.4, k = 2 ≈ 0.3, k ≥ 3 ≈ 0.3), at β 1 k = 1 carries ≈ 0.8 (`status-C.md` "C5 M1"; other seeds Parked) |
| Next | S4′ U3 (Qc′) once you decide 234; C10 U3 once you freeze it (233); the series at the heads' β (C5 M1's Parked: other seeds, centred cloud, LN1 frame, per-pile direction) is not scheduled: your call |
| Last closed | 2026-12-11: **S4′ U2** (Q2′'s precondition holds, every transition "not asked", 236; Q5′: induction forms on Tt4; §3.127); **C8′ (s3d)** "momentum-led, not recovering": alignment with the carried direction fades by 272, the turn stays (§3.128). 12-10's: `docs/state_log.md` "Last closed, moved 2026-12-11 05:10" |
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
- 220–223, 226: taken; `docs/state_log.md` "Blocked, moved 2026-12-11 05:10".
- 231. **C10 after U2:** (a) and (d) **taken on your "continue" as recommended (C10 U2, closed; confirm)**. (c) **drafted as C10 U3 (proposed; freeze is 233)**. Open: (b) L3 under another readability rule (post hoc; a paired bootstrap, #478 review 3); (e) F½'s dip at 384 (half-rate flat dips about as deep as A0, earlier; post hoc, U2 Parked).
- 233. **C10 U3's freeze** (`design-C10.md` "U3 (proposed)"): D1 the edit (a) residual-metric flip on 410m / (b) head swap F→A0 on 70m / (c) step-128 transplant; D2 heads (a) all / (b) the four 7d members against 4 random / (c) both; D3 S2's rules, or a placed lean; D4 410m only, or + 160m; D5 1 unit + close-out, or 2. **Recommend D1 (a-eig: the Schur flip is not unique), D2 (c), D3 (a), D4 (a), D5 (a).** GPU after S4′ U2 frees it.
- 234. **S4′'s 0.1 induction floor** reads Tu4 plain s0's weak head (0.066) as "no rise" (s1: 0.165, a rise); Q5′ ("either clause") and U3's Qc′ lean on it. Amend it after one run? (a) keep, describe beside; (b) amend post hoc. **Recommend (a).**
- 235. **S4′'s stability rule on Hapax:** Tu4 hapax s0 is "unstable" on plain held-out loss (12.5 %) and on its own kept targets too (7.1 %; `status-S.md`), so it leaves Q2′; 2 such seeds → a retrain at lr 3e-4. (a) keep the rule; (b) read each arm's own objective (same answer on s0). **Recommend (a).**
- 236. **S4′ Q2′ reads "not asked" on every transition** if its Hapax precondition holds: each of t0–t3 lacks a read rise on a stable run, and Hapax s2 is stable, so no retrain (`status-S.md` "Confound"). (a) as frozen, the paired differences beside; (c) Q2′ on the read rises as description (needs a "no rise" rule: t1 Hapax earlier, t2 later). **Recommend (a).** Read 13:52: as stated.
- 232. **After C8′ (s3v)** ("both needed", not robust; post hoc, XA's step is 0.89 of E's and turned ≈ 50°, so the label may read step size, #478 round 2): (d) the direction: **taken on your "continue" as recommended; (s3d) read 12-11: momentum-led, not recovering (confirm)**; (a) a foreign-but-matched control (256's weights with another order's 256 Adam state; 1–2 arms); (b) m against v (2 arms; v differs ≈ 4 % on the MLPs, so likely uninformative); (c) neither. **Recommend (d), then (a).**

## Open PRs and branches

#479 merged 2026-12-11 without its tip `4df0304` (the 20:30 stop's STATE), carried here; `status.sh` showed no open PRs on 12-12 10:57 (#481 merged). **Open: `claude/s3f-1212`** (unpushed work: none; pushed at `b268a2ec` + this STATE commit), no PR. `Mets-work` is on it. Worktrees on disk: `Mets-work`, `Mets-docs`. Merged branches deletable (yours): list in `state_log.md` 2026-12-09 21:55. `./scripts/status.sh` prints CI, smoke and PRs.

## Where things stand (one line each)

- Roadmap: `docs/ROADMAP.md` (Tracks A / B / C, §8 Track C candidates incl. C10, §10 decisions).
- Overview page (warmup thread; stages, OV turn, C10 U1, (s3v)): https://claude.ai/artifact/TA1LKXPqxiK8aBTPTYazuJ
- The two "repulsive phases" defined (12-11): https://claude.ai/artifact/3g4FFjpQAiZCVrYTCWpKSu
- Registry: 52 entries; one adjudication (P-A5); P-SCH1–12 scored in their notes (5 held, 7 failed); `claims/EVALUABILITY.md`; CLAIM-C withdrawn 2026-11-01.
- Mutation testing: scores and reasons in `docs/state_log.md` "Mutation testing, per module" and the slimming entry of 2026-12-09.
- Cards `docs/PHASES.md`; literature `docs/lit_ledger.md`; cost `docs/cost_log.md`.
- `results/p2d_pilot` (main tree) is quarantined: do not open.

## Machine

Local box, `/run/media/system/WDS_500`: conda `mets` (`miniforge3/envs/mets/bin/python`); an RTX 3080 the scripts hide (`CUDA_VISIBLE_DEVICES=""`), used for new forward passes and torch sweeps (`docs/compute_profile.md` "The GPU"). Env: `HF_HOME=<main>/data/hf HF_HUB_OFFLINE=1 HF_HUB_DISABLE_XET=1 METS_RESULTS_DIR=<main>/data/phase12`, plus `METS_REPO=$PWD METS_DATA=<main>/data` from a worktree. Storage: `Mets_hdd_storage` (→ `SSUNG_1TB`; ≤ 80 % full by `df`, yours 12-08), `HDD_1TB/mets_data`. pdfLaTeX `~/.local/bin/pdflatex`.

## Hazards (history: `LESSONS.md`)

- **`../Mets-work` holds `claude/s4u2-1210`; S4′'s queue and (s3d) have ended, so it may be removed (yours).** Both queues run from it; after #479 merges, leave the worktree and its branch in place (#479 review finding 4). Check with `pgrep -f '^bash ./queue_u2'` (anchored: LESSONS 2).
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
