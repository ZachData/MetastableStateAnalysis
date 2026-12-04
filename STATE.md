# STATE — read this first, and only this, to start

**Last updated:** 2026-12-03 (**The paper's readiness** (`claude/paper-ready-1203`, #445): builds (40 pp, 0 undefined), `paper_check` 0, but two copies (Blocked 215); a code-and-data statement drafted. **Overwrite this line.**)

## What this is

Metastable clustering of tokens in transformer residual streams (Geshkovski et al.'s particle
picture), measured on Pythia checkpoints, with pre-registered predictions (`claims/registry.json`).
One solo researcher (the user) + Claude. Tier 1 = exploratory, unregistered.

## Direction check (2026-12-03, the user's "not just following blindly")

| | |
|---|---|
| Holds up | The energy break (128–512) and OV's repulsive turn (1000–2000) on every model read; per-cluster, per-head effects are small (ROADMAP §1) |
| The product | The paper (`trackC_writeup/paper/`; two copies, 215); venue, posting yours (103 (a)) |
| 11-30 → 12-03 | 52 PRs: C8′'s seven sub-items on one small effect, then mutation testing, harness holes, review loops (real finds: #435, #437). No paper text; the research question (forces on shared subspaces, a toy induction model, §7a S4′) untouched |
| Process | Each unit = PR + CodeRabbit + `/challenge-pr` + answers; 22 open, 19 stacked |
| Proposed | The paper first, then research (214, yours); Claude's order: 212; stop the mutation slices and new C8′ items; process: 213 |

## Now

| | |
|---|---|
| Active | Blocked 212's queue as reordered below; one unit at a time |
| Last closed | C8′, 2026-12-02 (`status-C.md` "C8′ on one page"; `PROJECT.md` §3.98); the paper's word is "timing or age" (199 (a)) |
| Paused / closed | B7′ (re-gate queued); 1d paused; 1e, Phase 10, Tracks N, T, S closed; their old rows: `docs/state_log.md` "STATE.md before the 2026-12-03 rewrite" |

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
- 158, 163–165. §7's second C4 paragraph; training symmetry 163 (b′), (c), (d).
- 215. **The paper's two copies** (`status-C.md` "The paper's readiness"; absorbs 158's Overleaf): your 11-09 Overleaf rewrite vs the repo's `paper/` (+3.4k words since, abstract and §1 included): a merge. Put the Overleaf zip in the main tree; then which copy is canonical: (a) the repo, (b) Overleaf. **Recommend (a).**
- 116′. **Figure 13's Schur panel, reopened** (`/challenge-pr` on #444): the ½ correction you chose leaves 92 % of the panel as the block-size ratio (r 0.961; coefficient 1 leaves 76 %); it mostly counts repulsive directions (`frac_repulsive` r −0.979 with the raw); blocks 1–23 negative at 256–2000 under every correction. (a) Keep ½ with the honest caption (drawn, #444). (b) Draw `frac_repulsive` (what it mostly shows; plain meaning). (c) The residual after regressing size out (post hoc). **Recommended: (b).**
- 210. (b) re-read P-I1 at K = 50, open; (c) decided, queued.
- 212. **Claude's queue, reordered 2026-12-03 by the direction check (yours to overrule):** (1) figure 13 drawn (#444; 116′ open); (2) the paper's readiness, done (#445; 215; the C8 paste waits for it); (3) P6-R2/R4 `notes` (5); (4) the read hook (4); (5) P-I5's re-registration drafted (2); (6) P-ST1's readability check (41); (7) P-AB1's double count (208; it cannot score before B0); (8) the tie-share refusal (210 (c)); (9) `evalues`: `from_record` replays, `verify_ledger` checks alpha; (10) `p_value_p_t1` refuses (6); (11) B7′'s re-gate (115, ≈ 2 h GPU). **Dropped:** 210 (a)'s mutation slices (reopen if the module changes). **Done:** STATE's old rows out (196).
- 213. **Process (yours: `CLAUDE.md`).** (a) `/challenge-pr` only on PRs that change a result, a design, code a result reads, or the direction or process; housekeeping gets CodeRabbit only. (b) At 5 open PRs Claude stops and asks you to merge. (c) As is. **Recommended: (a) and (b).**
- 214. **The paper's finish line, and whether research waits for it.** (a) Done = a PDF that compiles and passes `paper_check` with C8's paragraph in or cut, figure 13 fixed, a code-and-data statement; posting stays yours; research (S4′) waits until then. (b) Research in parallel. (c) No paper focus. **Recommended: (a).**
- #424 would hide the Direction check (its digest keeps Now, Blocked, PRs). With STATE under the hook's cut (lint cap 9,000 bytes), **close #424** or add the section to its digest: yours.

## Open PRs and branches

A stack; merge in order (one merge of a tip merges everything under it): #426 → … → #441 → **#442** (CodeRabbit across the stack; merge it with #441, or `main` keeps the uncorrected ranges) → #443 (STATE rewrite) → #444 (figure 13) → #445 (paper readiness). Independent, from `641246f`: #423 (P-SCH12's scoring sentence), #424 (start-hook digest; less needed once STATE fits), #425 (ROADMAP §1's registry row). Each PR's `/challenge-pr` is answered. Per-PR notes: the pre-rewrite copy, "Open PRs". `../Mets-work` is on `claude/paper-ready-1203`, `../Mets-docs` on #425's branch, and the main tree at `43b48f6` (only untracked `data/`). `./scripts/status.sh` prints CI, smoke, PRs and mergeability.

## Where things stand (one line each)

- Roadmap: `docs/ROADMAP.md` (Tracks A / B / C, §8 Track C candidates, §10 decisions); C2's December target dropped 2026-12-03 (yours).
- Registry: 52 entries; one adjudication (P-A5, 2026-10-20); P-SCH1–12 are `measurement` rows scored in their notes (5 held, 7 failed); 16 of 52 can carry an e-value (`claims/EVALUABILITY.md`); CLAIM-C withdrawn 2026-11-01.
- Mutation testing: `core/evalues.py` 427/444, `adjudication.py` 608/626, `nulls.py` 355/367, `records.py` 247/249, `train_guard.py` 205/205; reasons in `tools/mutation_accepted.json`; history in `docs/state_log.md` "Mutation testing, per module". Parked: `populated`'s parent reason (#442).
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
