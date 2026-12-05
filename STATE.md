# STATE — read this first, and only this, to start

**Last updated:** 2026-12-05 (B7′ closed (218 (a)); B7′ (c) opened (219 (a)) and read (units 1, 1b); on your "keep working", yours to overrule. **Overwrite this line.**)

## What this is

Metastable clustering of tokens in transformer residual streams (Geshkovski et al.'s particle
picture), measured on Pythia checkpoints, with pre-registered predictions (`claims/registry.json`).
One solo researcher (the user) + Claude. Tier 1 = exploratory, unregistered.

## Direction check (2026-12-03, the user's "not just following blindly")

| | |
|---|---|
| Holds up | The energy break (128–512) and OV's repulsive turn (1000–2000) on every model read; per-cluster, per-head effects are small (ROADMAP §1) |
| The product | The paper (`trackC_writeup/paper/`; two copies, 215); venue, posting yours (103 (a)) |
| Process | Each unit = PR + CodeRabbit; `/challenge-pr` only on substantive PRs (213 (a), 2026-12-05, `CLAUDE.md` Stop 9); work stacks on top (the user, 12-04) |
| Decided 2026-12-05 | No paper focus: research continues, the paper later (214 (c), the user's); the repo's `paper/` is canonical (215 (a)) |

## Now

| | |
|---|---|
| Active | **B7′ (c), which tokens the kept partners are** (219 (a)): read 2026-12-05 after the reserve (jackknife): kept partners are induction (1000–4000), then mostly offset 0–1; beyond offset 1 (post hoc) induction kept more at every step, content kept less early only (`status-B.md` "B7′ (c) units 1 and 1b"). Next: close-out |
| Last closed | **B7′, 2026-12-05** (`status-B.md` "B7′ on one page"; `PROJECT.md` §3.102): with second sinks dropped, non-sink partners persist at mid-depth in every prompt (not at 13–15), on 6–19 % of B7's rows; rerouting not established; carried (b)–(d) in ROADMAP's B7′ row. Before: C8′, 2026-12-02 (§3.98; the paper's word "timing or age", 199 (a)) |
| Paused / closed | 1d paused; 1e, Phase 10, Tracks N, T, S closed; their old rows: `docs/state_log.md` "STATE.md before the 2026-12-03 rewrite" |

## Blocked on the user

*Open items only, one line each; full texts in `docs/state_log.md` (decided items, and the pre-rewrite copy). Numbers stay stable.*

- 2. P-I1's 12 prompts (`tools/run/behavioural.py` refuses them until you decide). **P-I5 on `L0H3`: three problems** (`p7_motifs/draft-P-I5-L0H3.md`): (a) fix the control, then a new entry; (b) as is; (c) none. **Recommend (c).**
- 5. **Still open:** whether `model` fits Pythia before P6-R4 runs (`docs/PHASE_REVIEW.md` Parked 6).
- 6. **Still open:** which runs P-T1 / P-M1 are scored on; the 10 `data/analysis/` scripts' default tree.
- 7. Which rung for P-I7 and the first Phase 8 registration (`status-8.md` card). **P-ST1** (41 (a); §3.101): at its α it reads only cells with raw ER just under 69.3, its outcome fixed by geometry. (a) Drop it from this decision; (b) keep it if the rung's ER sits under 69.3 (measure first); (c) read 410m's real placement first (≈ 2.5 h). Rejected: re-placing α per cell. **Recommend (a).**
- 9. P-S1's matched-k rule (`docs/PHASE_SYNTHESIS.md` §3.2); CLAIM-C's scorer: pin or recalibrate.
- 11, 19. 1d: unit 2's trained readings, whether the next unit reads L0, (b)'s specificity (`status-1d.md`).
- 12. **Still open:** you post the HDBSCAN reports (`docs/upstream/hdbscan_ties.md`).
- 40. 10.3: dropped from Phase 10, or run after it (F14 keeps both).
- 78. Whether H0-RESIST implies P-A5's h0 (`claims/CLAIMS.md` H-RESIST (i)).
- 158, 163–165. §7's second C4 paragraph; training symmetry 163 (b′), (c), (d).
- 215. *(Decided (a), 2026-12-05, the user's: the repo's `paper/` is canonical.)* **Still yours:** put the Overleaf zip in the main tree; Claude then merges your 11-09 rewrite into `paper/` (`status-C.md` "The paper's readiness").
- 210. (b) re-read P-I1 at K = 50, open; (c) done. It changed the module, so 210 (a)'s slices may reopen (212): yours; **recommend: leave dropped** (paper first).
- 212. **Claude's queue (2026-12-03):** (1)–(12) done by 2026-12-05 (#444–#456; the C8 paste waits on 215); empty after 218. **Dropped:** 210 (a)'s mutation slices (reopen if the module changes).
- 216. **A tie-refused run and the ledger** (#449, review 1): none written; refusal depends on the outcome. (a) e = 1 fills the slot. (b) Withheld p, ledger only. (c) As is. **Recommend (b)**: exact validity.
- 220. **Does 219 (a) also hand B7′ (c)'s design freeze to Claude?** (#458 review, 5; B7's, B7′'s were yours; C8′ (h), (m) Claude's.) Taken as yes; overruling re-runs on your design.
- 116″. **Figure 13's panel is not E2** (#453 review 1: a count per block; E2 is a mass-weighted share per head). Keep, or draw E2's per block?
- #424 (the hook digest) was merged 2026-12-05. On this STATE (8.7k characters, under its 9.5k budget) it still prints only Now, Blocked and PRs, dropping Direction check, Where things stand, Machine, Hazards and Map. **Recommend:** print STATE whole when it fits the budget (one condition in `scripts/hooks/state_digest.py`). Yours.

## Open PRs and branches

A stack; merge in order (one merge of a tip merges everything under it): #426 → … → #441 → **#442** (CodeRabbit across the stack; merge it with #441, or `main` keeps the uncorrected ranges) → #443 … #453 (the 12-03 queue: STATE rewrite, figure 13, paper readiness, registry notes, read hook, P-AB1, tie share, P-ST1, ledger, P-T1; titles on GitHub) → #454 (B7′ unit 1b, `claude/b7p-1b-1204`) → #455 (B7′ unit 1c, `claude/b7p-1c-1205`, with `origin/main` merged in; `/challenge-pr` answered) → #456 (B7′ unit 2, `claude/b7p-2-1205`) → #457 (B7′'s close-out, `claude/b7p-close-1205`) → #458 (B7′ (c) unit 0, `claude/b7pc-0-1205`) → this PR (units 1, 1b, `claude/b7pc-1-1205`). **#424–#430 were merged by the user on 2026-12-05**; #431 is the stack's bottom. Every `/challenge-pr` answered. Per-PR notes: the pre-rewrite copy, "Open PRs". `../Mets-work` is on `claude/b7pc-1-1205`, `../Mets-docs` on `claude/fig13-frac-1204`, and the main tree at `43b48f6` (only untracked `data/`). `./scripts/status.sh` prints CI, smoke, PRs and mergeability.

## Where things stand (one line each)

- Roadmap: `docs/ROADMAP.md` (Tracks A / B / C, §8 Track C candidates, §10 decisions); C2's December target dropped 2026-12-03 (yours).
- Registry: 52 entries; one adjudication (P-A5, 2026-10-20); P-SCH1–12 are `measurement` rows scored in their notes (5 held, 7 failed); 16 of 52 can carry an e-value (`claims/EVALUABILITY.md`); CLAIM-C withdrawn 2026-11-01.
- Mutation testing: `core/evalues.py` 427/444, `adjudication.py` 623/640, `nulls.py` 355/367, `records.py` 247/249, `train_guard.py` 205/205; reasons in `tools/mutation_accepted.json`; history in `docs/state_log.md` "Mutation testing, per module". Parked: `populated`'s parent reason (#442).
- Cards `docs/PHASES.md`; literature `docs/lit_ledger.md`; cost `docs/cost_log.md`.
- Carried TODOs (rank thresholds, per-head Fiedler, `beta_eff_per_head`, …): the pre-rewrite copy.
- `results/p2d_pilot` (main tree) is quarantined: do not open.

## Machine

Local box, `/run/media/system/WDS_500`: conda `mets` (`miniforge3/envs/mets/bin/python`); an RTX 3080 the scripts hide (`CUDA_VISIBLE_DEVICES=""`), used for new forward passes and torch sweeps (`docs/compute_profile.md` "The GPU"). Env: `HF_HOME=<main>/data/hf HF_HUB_OFFLINE=1 HF_HUB_DISABLE_XET=1 METS_RESULTS_DIR=<main>/data/phase12`, plus `METS_REPO=$PWD METS_DATA=<main>/data` from a worktree. Storage: `Mets_hdd_storage` (< 250 GB), `HDD_1TB/mets_data`. pdfLaTeX: `~/.local/bin/pdflatex`. Cloud and fleet boxes: the pre-rewrite copy.

## Hazards (history: `LESSONS.md`)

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
