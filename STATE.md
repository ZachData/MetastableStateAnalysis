# STATE — read this first, and only this, to start

**Last updated:** 2026-12-07 (on your "continue on state for 5hrs": C8′ (p″) opened, the dose curve at late timing; U0 pushed, U1 training. #469 merged 12-07. **Overwrite this line.**)

## What this is

Metastable clustering of tokens in transformer residual streams (Geshkovski et al.'s particle
picture), measured on Pythia checkpoints, with pre-registered predictions (`claims/registry.json`).
One solo researcher (the user) + Claude. Tier 1 = exploratory, unregistered.

## Direction check (2026-12-03, the user's "not just following blindly")

| | |
|---|---|
| Holds up | The energy break (128–512) and OV's repulsive turn (1000–2000) on every model read; per-cluster, per-head effects are small (ROADMAP §1) |
| The product | The paper (`trackC_writeup/paper/`; two copies, 215); venue, posting yours (103 (a)) |
| Process | Each unit = PR + CodeRabbit; `/challenge-pr` only on substantive PRs (213 (a), 2026-12-05, `CLAUDE.md` Stop 9); **one PR per session, not a stack**: `main`'s checks are strict, so each stacked merge cost an update + ≈ 13 min CI (2026-12-06); **merge only the newest PR** (`LESSONS.md` 8, 2026-12-06) |
| Decided 2026-12-05 | No paper focus: research continues, the paper later (214 (c), the user's); the repo's `paper/` is canonical (215 (a)) |

## Now

| | |
|---|---|
| Active | **C8′ (p″)** (Claude's pick on your "continue on state for 5hrs", yours to overrule; `design-C8pppp.md`): late overshoots at 1.58 and 1.70 on the third order, U1 training. **S4′ (toys)**: design proposed, the 12 runs wait for 224 |
| Last closed | **C8′ (p), 2026-12-06** (226 (c); `status-C.md` "C8′ (p) on one page"; §3.108): the transient is present at every early overshoot read, its size rising steeply without a jump in 1.42–1.58× peak (a switch-on, if any, below 1.42; #469 review). Before: (n2), B7′ (c″), (o″) |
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
- 220–223. *(Taken on your "keep working"; `docs/state_log.md`.)*
- 224. **S4′'s freeze, D1–D7** (`design-S4p.md` "Decisions"; 12 runs, ≈ 16 GPU-h, ≈ 60 GB). **Recommend D1–D4 (a), D5 (b), D6–D7 (a).** **(i) passes only at 8.84, not the drafted 8.52**, yours (#466; `status-S.md` "S4′ unit 1a").
- 225. **Do C8′ (o′), (o″), (n2) move the paper's "timing or age"?** (199 (a) stands; §3.105–7: three orders in sign, one fresh, no cross-run test.) (a) Keep it, add one sentence. (b) "Timing" relative to the restart, additive age named; text `draft-C8-paper.md` "If 225 (b)". **Recommend (b)**.
- 226. **After (n2):** (a) (n3), a registered sign test on four more fresh orders (≈ 10.8 GPU-h); (b) S4′'s runs once 224 is frozen; (c) (p), done 12-06; (d) B7′ (d′); new: (p′), (p″) (ROADMAP §8 C8′). **Recommend (b)**, else (a) (ROADMAP §10 44).
- 116″. **Figure 13's panel is not E2** (#453 review 1: a count per block; E2 is a mass-weighted share per head). Keep, or draw E2's per block?
- #424's hook digest (merged 12-05) prints only Now, Blocked and PRs, though this STATE fits its 9.5k budget. **Recommend:** print STATE whole when it fits (one condition in `scripts/hooks/state_digest.py`). Yours.

## Open PRs and branches

#469 merged 2026-12-07 (C8′ (p)). Branch `claude/next-1207` (C8′ (p″)), its PR opened at the unit's close; `claude/c8pp-1206` (merged) is deletable, yours. `../Mets-docs` (merged branch) is removable, yours; the main tree is behind at `43b48f6`. `./scripts/status.sh` prints CI, smoke and PRs.

## Where things stand (one line each)

- Roadmap: `docs/ROADMAP.md` (Tracks A / B / C, §8 Track C candidates, §10 decisions); C2's December target dropped 2026-12-03 (yours).
- Overview page (2026-12-06; what, why, the warmup thread, what next): https://claude.ai/artifact/TA1LKXPqxiK8aBTPTYazuJ
- Registry: 52 entries; one adjudication (P-A5, 2026-10-20); P-SCH1–12 are `measurement` rows scored in their notes (5 held, 7 failed); 16 of 52 can carry an e-value (`claims/EVALUABILITY.md`); CLAIM-C withdrawn 2026-11-01.
- Mutation testing: `core/evalues.py` 427/444, `adjudication.py` 623/640, `nulls.py` 355/367, `records.py` 247/249, `train_guard.py` 205/205; reasons in `tools/mutation_accepted.json`; history in `docs/state_log.md` "Mutation testing, per module". Parked: `populated`'s parent reason (#442).
- Cards `docs/PHASES.md`; literature `docs/lit_ledger.md`; cost `docs/cost_log.md`.
- Carried TODOs (rank thresholds, per-head Fiedler, `beta_eff_per_head`, …): the pre-rewrite copy.
- `results/p2d_pilot` (main tree) is quarantined: do not open.

## Machine

Local box, `/run/media/system/WDS_500`: conda `mets` (`miniforge3/envs/mets/bin/python`); an RTX 3080 the scripts hide (`CUDA_VISIBLE_DEVICES=""`), used for new forward passes and torch sweeps (`docs/compute_profile.md` "The GPU"). Env: `HF_HOME=<main>/data/hf HF_HUB_OFFLINE=1 HF_HUB_DISABLE_XET=1 METS_RESULTS_DIR=<main>/data/phase12`, plus `METS_REPO=$PWD METS_DATA=<main>/data` from a worktree. Storage: `Mets_hdd_storage` (< 250 GB), `HDD_1TB/mets_data`. pdfLaTeX: `~/.local/bin/pdflatex`. Cloud and fleet boxes: the pre-rewrite copy.

## Hazards (history: `LESSONS.md`)

- While a PR is unmerged the hook prints `main`'s STATE; read the PR tip's (`LESSONS.md` 1; hook fix yours).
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
