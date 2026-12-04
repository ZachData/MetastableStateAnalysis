# STATE — read this first, and only this, to start

**Last updated:** 2026-12-03 (**STATE rewritten**, `claude/state-1203`, stacked on #442: 39.5 → ≈ 9 kB, so the start hook can print it whole; the old file is verbatim in `docs/state_log.md` "STATE.md before the 2026-12-03 rewrite"; a direction check added, Blocked 212 reordered paper-first, process proposal 213. **Overwrite this line; do not prepend.**)

## What this is

Metastable clustering of tokens in transformer residual streams (Geshkovski et al.'s particle
picture), measured on Pythia checkpoints, with pre-registered predictions (`claims/registry.json`).
One solo researcher (the user) + Claude. Tier 1 = exploratory, unregistered.

## Direction check (2026-12-03, at the user's "make sure we're not just following blindly")

| | |
|---|---|
| What holds up | The energy break at 128–512 and the OV spectrum's repulsive turn at 1000–2000 (410m), read on every model (`paper/` §5); the anti-collapse force is global; per-cluster and per-head effects came out small (ROADMAP §1) |
| The product | `trackC_writeup/paper/main.tex` (≈ 20k words, last edited 2026-11-26). C8/C8′'s §7 paragraph is drafted, not pasted (`draft-C8-paper.md`). Rewrite, venue, posting: yours (Blocked 103 (a)) |
| Where 11-30 → 12-03 went | ≈ 35 PRs. C8′'s seven sub-items each narrowed one small effect (early above late, within one data-order re-shuffle). Then mutation testing of five `core/` modules, harness holes, review loops. None moved the paper text or the research question (forces on shared subspaces, a toy induction model: ROADMAP §7a S4′, unscheduled) |
| Process cost | Each unit = PR + CodeRabbit + `/challenge-pr` + answers, often a follow-up PR; 20 PRs open, 17 stacked. Answering reviews of reviews is now a large share of units |
| Recommended | (1) The paper first: figure 13 (116, decided), then a readiness pass. (2) The cheap decided items. (3) What lets a registered row score (P-I5's draft, P-ST1's check). (4) Research after the paper: the toy induction model and forces on subspaces. (5) **Stop** `changepoint_colocation`'s mutation slices and new C8′ items unless the paper needs them. (6) Process: Blocked 213 |

## Now

| | |
|---|---|
| Active | Blocked 212's queue as reordered below; one unit at a time |
| Last closed | C8′, 2026-12-02 (`status-C.md` "C8′ on one page"; `PROJECT.md` §3.98); the paper's word is "timing or age" (199 (a)) |
| Paused / closed | B7′ (re-gate queued, 115 (b)); 1d paused 2026-10-06; 1e, Phase 10, Tracks N, T, S closed; candidates: ROADMAP §7–§8 |
| Moved out | the 1e, 1d, B7′, C8′ and phase-review rows: `docs/state_log.md` "STATE.md before the 2026-12-03 rewrite" |

## Blocked on the user

*Open items only, one line each; full texts in `docs/state_log.md` (decided items, and the pre-rewrite copy). Numbers stay stable.*

- 2. P-I1's 12 prompts (`tools/run/behavioural.py` refuses them until you decide). P-I5 on `L0H3`: Claude drafts, the registry edit is yours.
- 4. **Still open:** the read hook, wired by Claude on your approval at the prompt (212 (4)).
- 5. **Still open:** whether `model` fits Pythia before P6-R4 runs (`docs/PHASE_REVIEW.md` Parked 6).
- 6. **Still open:** which runs P-T1 / P-M1 are scored on; the 10 `data/analysis/` scripts' default tree.
- 7. Which rung for P-I7 and the first Phase 8 registration (`status-8.md` card).
- 9. P-S1's matched-k rule (`docs/PHASE_SYNTHESIS.md` §3.2); CLAIM-C's scorer: pin or recalibrate.
- 11, 19. 1d: unit 2's trained readings, whether the next unit reads L0, (b)'s specificity (`status-1d.md`).
- 12. **Still open:** you post the HDBSCAN reports (`docs/upstream/hdbscan_ties.md`).
- 40. 10.3: dropped from Phase 10, or run after it (F14 keeps both).
- 78. Whether H0-RESIST implies P-A5's h0 (`claims/CLAIMS.md` H-RESIST (i)).
- 158, 163–165. `paper/` §7's second C4 paragraph; Overleaf; training symmetry 163 (b′), (c), (d).
- 210. (b) re-read P-I1 at K = 50, open; (c) decided, queued.
- 212. **Claude's queue, reordered 2026-12-03 by the direction check (yours to overrule):** (1) figure 13's panels (116); (2) a paper readiness pass (compile, `paper_check`, the C8 paragraph on a branch for your cut, a code-and-data statement drafted); (3) P6-R2/R4 `notes` (5); (4) the read hook (4); (5) P-I5's re-registration drafted (2); (6) P-AB1's double count (208; P-AB1 cannot score before B0); (7) the tie-share refusal (210 (c)); (8) `evalues`: `from_record` as the replay path, `verify_ledger` checks alpha; (9) `p_value_p_t1` refuses (6); (10) P-ST1's readability check (41); (11) B7′'s plant and re-gate (115, ≈ 2 h GPU). **Dropped:** 210 (a)'s mutation slices (reopen if the module changes). **Done:** STATE's old rows out (196).
- 213. **Process (yours: `CLAUDE.md`).** (a) `/challenge-pr` only on PRs that change a result, a design or code a result reads; docs and housekeeping get CodeRabbit only. (b) At 5 open PRs Claude stops opening new ones and asks you to merge. (c) Leave as is. **Recommended: (a) and (b)**: reviews of review answers are a large share of units, and a 17-deep stack is reviewed by no one.

## Open PRs and branches

A stack; merge in order (one merge of a tip merges everything under it): #426 → … → #441 → **#442** (CodeRabbit across the stack; merge it with #441, or `main` keeps the uncorrected ranges) → #443 (this rewrite). Independent, from `641246f`: #423 (P-SCH12's scoring sentence), #424 (start-hook digest; less needed once STATE fits), #425 (ROADMAP §1's registry row). Each PR's `/challenge-pr` is answered. Per-PR notes: the pre-rewrite copy, "Open PRs". `../Mets-work` is on `claude/state-1203`, `../Mets-docs` on #425's branch, and the main tree at `43b48f6` (only untracked `data/`). `./scripts/status.sh` prints CI, smoke, PRs and mergeability.

## Where things stand (one line each)

- Roadmap: `docs/ROADMAP.md` (Tracks A / B / C, §8 Track C candidates, §10 decisions); C2's December target dropped 2026-12-03 (yours).
- Registry: 52 entries; one adjudication (P-A5, 2026-10-20); P-SCH1–12 are `measurement` rows scored in their notes (5 held, 7 failed); 16 of 52 can carry an e-value (`claims/EVALUABILITY.md`); CLAIM-C withdrawn 2026-11-01.
- Mutation testing: `core/evalues.py` 427/444, `adjudication.py` 608/626, `nulls.py` 355/367, `records.py` 247/249, `train_guard.py` 205/205; reasons in `tools/mutation_accepted.json`; history in `docs/state_log.md` "Mutation testing, per module". Parked: `populated`'s parent reason (#442).
- Phases: `docs/PHASES.md` (cards); the reading pages: https://claude.ai/artifact/4XpsFmVMTegjjgQNKfw7uS (Phase 10), https://claude.ai/artifact/LqzqGbjs4A8xRgJxf5SDFN (since).
- Literature: `docs/lit_ledger.md`; training symmetry: `MATH_TRAINING_SYMMETRY.md`.
- Cost: `docs/cost_log.md` (a row per unit), `tools/session_cost.py`; run-and-watch goes to the `runner` agent.
- Carried TODOs (rank thresholds on the normed scale, per-head Fiedler, `beta_eff_per_head`, 1c/2d on artifacts, the energy PNGs' citation, `core/beta_eff.py`'s ×8 naming): the pre-rewrite copy, "Where things stand".
- `results/p2d_pilot` (main tree) is quarantined: do not open.

## Machine

Local box, `/run/media/system/WDS_500`: conda `mets` (`miniforge3/envs/mets/bin/python`); an RTX 3080 the scripts hide (`CUDA_VISIBLE_DEVICES=""`), used for new forward passes and torch sweeps (`docs/compute_profile.md` "The GPU"). Env: `HF_HOME=<main>/data/hf HF_HUB_OFFLINE=1 HF_HUB_DISABLE_XET=1 METS_RESULTS_DIR=<main>/data/phase12`, plus `METS_REPO=$PWD METS_DATA=<main>/data` from a worktree. Bulk storage: `Mets_hdd_storage` (kept under 250 GB), `HDD_1TB/mets_data`. pdfLaTeX: `~/.local/bin/pdflatex` (distrobox `latex`). The cloud container and the fleet box: the pre-rewrite copy, "Machine and environments".

## Hazards (history: `LESSONS.md`)

- From a worktree set `METS_DATA=<main>/data`; untracked files (PDFs, `data/`) live only in the main tree.
- `git fetch` and recheck HEAD before every commit. Push with the default SSH key; never set `GIT_SSH_COMMAND`.
- PRs target `main`; confirm a merge with `git merge-base --is-ancestor <tip> origin/main`; after merging main into a branch run `python scripts/merge_drops.py`; resolve conflicts locally, never in GitHub's editor.
- Open the first output and check it is populated before a batch; check the tree before trusting a doc.
- `./scripts/check.sh && git commit`, never `;`. A headless `/challenge-pr` exiting 0 may have posted nothing.
- An edit to a module under mutation testing can stale an accepted reason: re-run mutmut, never paste a hash.

## Map (open only what the task needs)

| need | file |
|---|---|
| Phase → directory | `INDEX.md` |
| Phase detail, numbers, re-runs | `<phase>/status-N.md` |
| History and the §3.x record | `PROJECT.md` via `docs/index/PROJECT.idx.md` (line ranges) |
| What went wrong, the rule it produced | `LESSONS.md` |
| STATE's old text, decided items | `docs/state_log.md` (grep it; never read whole) |
| Writing a record / a trainer's stops | `core/records.write_record`; `core/train_guard.py` |
