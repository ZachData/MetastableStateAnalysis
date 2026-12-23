# STATE — read this first, and only this, to start

**Last updated:** 2026-12-23 05:28 (C8′ (d) resumed after a reboot; 12-21: X19c refused at its gate (258); X18 closed; X19d drafted (259); PR #493). **Overwrite this line.**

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
| Active | **Running (resumed 12-23 05:20, detached): C8′ (d)** (X13's first; `design-C8pd.md`, frozen by Claude, delegated): F⅒ continued 1000 → 4000, from `resume.pt` at 2729 (`WDS_500/mets_ckpt/c8pd/Ft4`); K1, K3 pass; training ends ≈ 12-23 15:00, then `after.sh` (queued) reads, ≈ 1 h → `after.exit`. If cut: `python -m trackC_writeup.c8pd_train train` resumes. **Closed 12-21: X19c** (below), **X18** (the joint timeline after A3, frozen by Claude, delegated; every row re-reads; the later rows sit in one 1000–4000 window; `status-C.md` "X18 on one page", page https://claude.ai/artifact/PWEYoSUwn37xTZzAF9Afh8). 12-20's: `state_log.md` "Moved 2026-12-21" |
| Read 12-21 | **X19c** (frozen by you 12-20, 254): **refused at its gate**: a repulsive projection on a *random* span of the same rank and strength returns 0.84–0.86 of the flip's NLL, beyond the planted half-undo (0.79), so "partly" cannot be read. As computed without the gate, "replaced" (the data's top-50 span returns **0.915**, beyond all nulls); but the nulls share ≈ 39 % of that span; at k = 10 the span beats every null (0.41 against ≤ 0.28); the attractive sign **−0.23**. **At k = 50 the sign carries most of the return; the span shows at k = 10** (258; #493 challenge answered). Per layer (scored, G): L10 "not replaced", L11 "partly", four refused. `status-C.md` "X19c on one page" |
| Next | In your order (12-20 20:35): ~~X18~~ (done 12-21), ~~X19d~~ (drafted 12-21, `design-X19d.md`; 259), ~~X1e Parked~~ (already done as C8′ (s3x); nothing run: `EXTENDED_STATE` X1e), **X13** (C8′ (d) running; (e)–(g) after). Each opens with a design (exit, budget, calibration gate) |
| Delegation (20:35, until you are back) | **Claude may freeze a design at its own recommendation and run it**, recorded "frozen by Claude, delegated" and listed for your review in `state_log.md` "Delegated freezes". Limits: tier 1 only; never the registry; never a choice a Blocked item reserves for you; X19d draft only; no GPU cap; stop when the queue above is dry |
| Paused / closed | 1d paused; 1e, Phase 10, Tracks N, T, S closed (`docs/state_log.md`) |

## Blocked on the user

*Open items only, one line each; full texts in `docs/state_log.md` (decided items, and the pre-rewrite copy). Numbers stay stable.*

- 2, 5, 6, 7, 9, 11, 12, 19, 40, 78, 158, 163–165, 215, 220–223, 226: older, still yours; moved to `docs/EXTENDED_STATE.md` §5 on 12-12.
- 231, 232, 234–237, 240–257 decided by you (12-17 to 12-20; 256, 257 (a) at 20:35): `state_log.md` "Blocked pointers, moved 2026-12-20 14:15", "Decided 2026-12-20 16:15", "Decided 2026-12-20 20:35".
- 258. **X19c refused at its gate** (random-span nulls, sharing part of the span, return nearly as much as the data's span): (a) leave it; (b) X19c′, one ≈ 15 min GPU unit: nulls outside the span, matched on data energy, an isotropic shrink, compared along a dose curve. **Recommend (b).** Full text `state_log.md` "Blocked 258".
- 259. **X19d drafted** (`design-X19d.md`, ROADMAP §8 C11 candidate): open it? If so D1 the constraint, D2 a 70m pilot first, D3 the control, D4 the horizon, D5 tier. ≈ 5 GPU-days at 160m. **Recommend opening it after 258, with D1 (e), D2 (b), D3 (a), D4 (a), D5 (a).** Full text `state_log.md` "Blocked 259".
- Merge **the newest PR alone** (this session's; it carries #483–#492; clears the smoke's red), then pull the main tree: it is on 2026-11-07's `main`, so only the newest branch holds the current STATE.
- `Mets_hdd_storage` is at 82 % by `df` (12-20 20:30), over your ≤ 80 %: what to free is yours.

## Open PRs and branches

#483–#492 open, each carrying the ones before. **This session: `claude/x19c-1221`** (checked out in `Mets`), branched from #492's tip, so its PR carries #483–#492 and this session's units as commits: **merge only the newest** (the nightly smoke's red on `main` is the Lanczos test fixed in #488; it clears on the merge). CodeRabbit skips PRs over 100 files (#488, #489; stand-in local reviews recorded on them). **One folder, `Mets`** (the user's rule: CLAUDE.md Start 4); do not switch its branch while a run executes from it. Merged branches deletable (yours): list in `state_log.md` 2026-12-09 21:55. `./scripts/status.sh` prints CI, smoke and PRs.

## Where things stand (one line each)

- Queue beyond this week, uncapped: `docs/EXTENDED_STATE.md`. Plan and why: `docs/ROADMAP.md` (Tracks A / B / C, §8 candidates, §10 decisions).
- Pages: X19 and X19′, C8′ below; older ones (overview, repulsive phases, C5 chain, prompt library, C10 U3) in `docs/EXTENDED_STATE.md` §4.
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

- `x19g2.py` hashes its pass into its records (`meas`); `s4p_u3.py`, `x21f.py`, `x21e.py` hash themselves into their records: an edit stales them. Never edit `c8ps3[pqrtu]_train.py`, `c8pforeign_train.py` or `c8ps3t.py` (hashes in `meta.json`, `wrapper.json` and the read; `c8ps3t.py` was last amended before any record, 243 (c)). A runner that hashes its own source per record (`x19*.py`, `c10_*.py`, `s2.py`) freezes that file until it exits (LESSONS 3, 12-16). Check a queue with `pgrep -f '^bash ./queue_u2'` (anchored: LESSONS 2).
- While a PR is unmerged the hook prints `main`'s STATE; read the PR tip's (`LESSONS.md` 1; hook fix yours).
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
