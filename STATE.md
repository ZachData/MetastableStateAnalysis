# STATE — read this first, and only this, to start

**Last updated:** 2026-12-13 09:10 (your "continue from state for at least 6hrs", started 05:08, ends 11:08: C8′ (s3f), C5 M1x, C5 M1n, C5 M1l, C5 M1d, C5 M1r, M1e, M1s, M1t, M1u, M1v and M1w closed, PR #482). **Overwrite this line.**)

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
| Active | Nothing running (12-13 09:10). **Closed 12-13** (`status-C.md`, PR #482): **C8′ (s3f)** (232 (a), you to confirm) "graded" (items only; one foreign state; the loss overshoot stays ≈ 0.9 of E's): a foreign state of A0's own age lets 0.19 of E's counted excess through (XA's 0.09). **C5 chain** (X2–X3k): the raw k ≥ 3 pile is a Gaussian's, the centred one not; the centred *drop* sits in same-id pairs (M1l), the *excess* vanishes with them masked (M1r), dropping rows leaves 0.12–0.18 (0.06–0.07 with the full cloud's centring, M1e); on 410m the raw break survives one token per id, on 70m its date moves (M1s, M1t); **identical tokens part, measured (M1u)**: centred cosine 1 → 0.4–0.85 in ≈ 6 layers; **attention starts it, MLPs write most of the end state (M1v); attention of layers 0–5 jointly is needed (M1w, an acausal patch; M1y re-does it)** |
| Closed 12-11 | **C5 M1** (seed 0; its other seeds are C5 M1x, above) |
| Next | S4′ U3 once you decide 234; C10 U3 once you freeze it (233); then **the queue in `docs/EXTENDED_STATE.md` §1** (X1b: a second foreign state for (s3f); Library L′ (a), X11) |
| Last closed | 2026-12-11: **S4′ U2** (Q2′'s precondition holds, every transition "not asked", 236; Q5′: induction forms on Tt4; §3.127); **C8′ (s3d)** "momentum-led, not recovering": alignment with the carried direction fades by 272, the turn stays (§3.128). 12-10's: `docs/state_log.md` "Last closed, moved 2026-12-11 05:10" |
| Paused / closed | 1d paused; 1e, Phase 10, Tracks N, T, S closed (`docs/state_log.md`) |

## Blocked on the user

*Open items only, one line each; full texts in `docs/state_log.md` (decided items, and the pre-rewrite copy). Numbers stay stable.*

- 2, 5, 6, 7, 9, 11, 12, 19, 40, 78, 158, 163–165, 215, 220–223, 226: older, still yours; moved to `docs/EXTENDED_STATE.md` §5 on 12-12.
- 231. **C10 after U2:** (a) and (d) **taken on your "continue" as recommended (C10 U2, closed; confirm)**. (c) **drafted as C10 U3 (proposed; freeze is 233)**. Open: (b) L3 under another readability rule (post hoc; a paired bootstrap, #478 review 3); (e) F½'s dip at 384 (half-rate flat dips about as deep as A0, earlier; post hoc, U2 Parked).
- 233. **C10 U3's freeze** (`design-C10.md` "U3 (proposed)"): D1 the edit (a) residual-metric flip on 410m / (b) head swap F→A0 on 70m / (c) step-128 transplant; D2 heads (a) all / (b) the four 7d members against 4 random / (c) both; D3 S2's rules, or a placed lean; D4 410m only, or + 160m; D5 1 unit + close-out, or 2. **Recommend D1 (a-eig: the Schur flip is not unique), D2 (c), D3 (a), D4 (a), D5 (a).** GPU after S4′ U2 frees it.
- 234. **S4′'s 0.1 induction floor** reads Tu4 plain s0's weak head (0.066) as "no rise" (s1: 0.165, a rise); Q5′ ("either clause") and U3's Qc′ lean on it. Amend it after one run? (a) keep, describe beside; (b) amend post hoc. **Recommend (a).**
- 235. **S4′'s stability rule on Hapax:** Tu4 hapax s0 is "unstable" on plain held-out loss (12.5 %) and on its own kept targets too (7.1 %; `status-S.md`), so it leaves Q2′; 2 such seeds → a retrain at lr 3e-4. (a) keep the rule; (b) read each arm's own objective (same answer on s0). **Recommend (a).**
- 236. **S4′ Q2′ reads "not asked" on every transition** if its Hapax precondition holds: each of t0–t3 lacks a read rise on a stable run, and Hapax s2 is stable, so no retrain (`status-S.md` "Confound"). (a) as frozen, the paired differences beside; (c) Q2′ on the read rises as description (needs a "no rise" rule: t1 Hapax earlier, t2 later). **Recommend (a).** Read 13:52: as stated.
- 232. **After C8′ (s3v)** ("both needed", not robust; post hoc, XA's step is 0.89 of E's and turned ≈ 50°, so the label may read step size, #478 round 2): (d) the direction: **taken on your "continue" as recommended; (s3d) read 12-11: momentum-led, not recovering (confirm)**; (a) a foreign-but-matched control (256's weights with another order's 256 Adam state; **taken on your "continue" as recommended; (s3f) read 12-13: "graded", 0.19 of E's excess, XA's 0.09 (confirm)**); (b) m against v (2 arms; v differs ≈ 4 % on the MLPs, so likely uninformative); (c) neither. **Recommend (d), then (a).**

## Open PRs and branches

#479 merged 2026-12-11 without its tip `4df0304` (the 20:30 stop's STATE), carried here. **This session: `claude/s3f-1212`** (`Mets-work`), PR **#482** (the 12-13 session's units are commits on it). Worktrees on disk: `Mets-work`, `Mets-docs`. Merged branches deletable (yours): list in `state_log.md` 2026-12-09 21:55. `./scripts/status.sh` prints CI, smoke and PRs.

## Where things stand (one line each)

- Queue beyond this week, uncapped: `docs/EXTENDED_STATE.md`. Plan and why: `docs/ROADMAP.md` (Tracks A / B / C, §8 candidates, §10 decisions).
- Overview page (warmup thread; stages, OV turn, C10 U1, (s3v)): https://claude.ai/artifact/TA1LKXPqxiK8aBTPTYazuJ
- The two "repulsive phases" defined (12-11): https://claude.ai/artifact/3g4FFjpQAiZCVrYTCWpKSu
- The C5 chain (mean's share, Gaussian null, same-id tokens, dedup, mask; 12-13): https://claude.ai/artifact/SksUL1X24Kk5dADJqbaTtA
- Registry: 52 entries; one adjudication (P-A5); P-SCH1–12 scored in their notes (5 held, 7 failed); `claims/EVALUABILITY.md`; CLAIM-C withdrawn 2026-11-01.
- Mutation testing: scores and reasons in `docs/state_log.md` "Mutation testing, per module" and the slimming entry of 2026-12-09.
- Cards `docs/PHASES.md`; literature `docs/lit_ledger.md`; cost `docs/cost_log.md`.
- `results/p2d_pilot` (main tree) is quarantined: do not open.

## Machine

Local box, `/run/media/system/WDS_500`: conda `mets` (`miniforge3/envs/mets/bin/python`); an RTX 3080 the scripts hide (`CUDA_VISIBLE_DEVICES=""`), used for new forward passes and torch sweeps (`docs/compute_profile.md` "The GPU"). Env: `HF_HOME=<main>/data/hf HF_HUB_OFFLINE=1 HF_HUB_DISABLE_XET=1 METS_RESULTS_DIR=<main>/data/phase12`, plus `METS_REPO=$PWD METS_DATA=<main>/data` from a worktree. Storage: `Mets_hdd_storage` (→ `SSUNG_1TB`; ≤ 80 % full by `df`, yours 12-08), `HDD_1TB/mets_data`. pdfLaTeX `~/.local/bin/pdflatex`.

## Hazards (history: `LESSONS.md`)

- **`../Mets-work` holds `claude/s3f-1212`** (its resume script `Mets_hdd_storage/c8p/s3f_resume.sh` has run and is finished). Check a queue with `pgrep -f '^bash ./queue_u2'` (anchored: LESSONS 2).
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
