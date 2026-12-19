# STATE — read this first, and only this, to start

**Last updated:** 2026-12-19 15:00 (your "continue from state for a minimum of 10hrs", from 14:16: **X19g″ closed: `L7H8` is a repeated-bigram head**; #489 round 1 answered; **lint rule 14** (written commit times); **X19h closed: the IOI floor and the OV turn's floor fall together, "same window"**). **Overwrite this line.**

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
| Active | Nothing running (15:00). **Closed 12-19:** X19g″, lint rule 14, X19h (below). **Closed 12-18:** X1c, X19a‴, S4′ (at its exit; `status-S.md` "S4′ on one page"), X21 (4 of 4; `status-C.md` "X21 on one page"). **Closed 12-17:** X20, X6, X19′ (`docs/state_log.md` "Active row, moved 2026-12-17 14:54") |
| Read 12-19 | **X19g″**: `L7H8` is a **repeated-bigram head** (matches the token with its predecessor), its direct write neutral; the frozen rule read "neither (attends: dup)" and its OV bar misses every known head (`status-C.md` "X19g″ on one page"; full text `state_log.md` "Moved 2026-12-19 15:00"). **X19h** (an open row, opened on your "continue"; `design-X19h.md`): arXiv 2610.04119's IOI floor replicates on our set (accuracy 0.42 [0.37, 0.47] at 1000) inside the OV turn's plateau (median E2 0.0 at 1000–3000): **"same window"** by the frozen earliest tie, "apart" by the latest (#489 round 2); a co-location, not a mechanism (E2 is not copying) (`status-C.md` "X19h on one page"). 12-18's reads: `state_log.md` "Moved 2026-12-19 14:31" |
| Next | Yours: Blocked 251; X19g″'s and X19h's Parked rows X19g‴, X19h′ (`EXTENDED_STATE.md` §1, yours). Then §1's open rows (X3s, X3t: yours) |
| Last closed | 12-16's (X19, C8′ (s3p)–(s3r)): `docs/state_log.md` "Active row, moved 2026-12-17 06:20" |
| Paused / closed | 1d paused; 1e, Phase 10, Tracks N, T, S closed (`docs/state_log.md`) |

## Blocked on the user

*Open items only, one line each; full texts in `docs/state_log.md` (decided items, and the pre-rewrite copy). Numbers stay stable.*

- 2, 5, 6, 7, 9, 11, 12, 19, 40, 78, 158, 163–165, 215, 220–223, 226: older, still yours; moved to `docs/EXTENDED_STATE.md` §5 on 12-12.
- 231. **C10 after U2:** (a) and (d) **taken on your "continue" as recommended (C10 U2, closed; confirm)**. (c) **run as C10 U3 (frozen by you, closed 12-15; 238)**. Open: (b) L3 under another readability rule (post hoc; a paired bootstrap, #478 review 3); (e) F½'s dip at 384 (half-rate flat dips about as deep as A0, earlier; post hoc, U2 Parked).
- 234–237, 240–244 decided by you 12-17: `state_log.md` "Decided 2026-12-17 09:33", "Blocked pointers, moved 2026-12-18 06:20".
- 245–249 decided by you 12-18 in session (245 (b), 246 frozen, 247 (c), 248 (a), 249 (b)): `state_log.md` "Decided 2026-12-18 06:32", "… 08:05", "… 09:13", "Blocked pointers, moved 2026-12-18 09:58".
- 250 decided by you 12-18 11:40: **frozen as proposed** (X1c runs); of §1's open rows you opened **X19a‴** only. Text: `state_log.md` "Decided 2026-12-18 11:40".
- 251. **After X1c and X19a‴, which Parked row (each closed at its budget):** (a) X19a‴'s span reach (PCs 11–50, K = 50 pass, GPU minutes; sets X19c's rank k); (b) (s3h) m against v on H (≈ 2.9 GPU-h); (c) a fifth state or a re-run (≈ 3.5 GPU-h, a noise floor for the rank); (d) none. **Recommend (a)**: cheapest, and it feeds X19c directly. Also: **confirm X19a‴'s freeze** (I froze it on your opening; else its label is description; #488 r4 finding 2). Also **confirm X19h's opening**: X19g″'s close-out labelled the row yours, and I opened it an hour later on your "continue" (no Blocked item held it); else its label is description.
- 232. **After C8′ (s3v):** (d), (a), and X6b, d, e taken on your "continue" ((s3d), (s3f) 0.19, (s3g) 0.59, (s3p)–(s3r)): **confirm**; (b) yours 12-15, read as (s3m). Full text: `state_log.md` "Blocked 232, moved 2026-12-17".

## Open PRs and branches

#483–#488 open; **this session's branch `claude/x19g2-1219`** (`Mets-work`) branches from #488's tip, so its PR carries all seven: **merge only the newest**. **CodeRabbit skips #489** (over its 100-file limit, as #488). **CodeRabbit did not review #488** (asked twice; it answers "Verify needs a billing update"; #487 was reviewed): yours. Worktrees on disk: `Mets-work`, `Mets-docs`. Merged branches deletable (yours): list in `state_log.md` 2026-12-09 21:55. `./scripts/status.sh` prints CI, smoke and PRs.

## Where things stand (one line each)

- Queue beyond this week, uncapped: `docs/EXTENDED_STATE.md`. Plan and why: `docs/ROADMAP.md` (Tracks A / B / C, §8 candidates, §10 decisions).
- Pages: X19 and X19′, C8′ below; older ones (overview, repulsive phases, C5 chain, prompt library, C10 U3) in `docs/EXTENDED_STATE.md` §4.
- X19, the OV turn (12-16): https://claude.ai/artifact/1uAPhjkM7s2yKEETgzNaQn; X19′ (12-17): https://claude.ai/artifact/RB3GMZ5xdM4jro1QantU2M
- X19g″ and X19h, the IOI floor inside the OV turn (12-19): https://claude.ai/artifact/5Xq7k6zewBK8ndJfdpbwrM
- Registry: 52 entries; one adjudication (P-A5); P-SCH1–12 scored in their notes (5 held, 7 failed); `claims/EVALUABILITY.md`; CLAIM-C withdrawn 2026-11-01.
- Mutation testing: scores and reasons in `docs/state_log.md` "Mutation testing, per module" and the slimming entry of 2026-12-09.
- Cards `docs/PHASES.md`; literature `docs/lit_ledger.md`; cost `docs/cost_log.md`.
- `results/p2d_pilot` (main tree) is quarantined: do not open.

## Machine

Local box, `/run/media/system/WDS_500`: conda `mets` (`miniforge3/envs/mets/bin/python`); an RTX 3080 the scripts hide (`CUDA_VISIBLE_DEVICES=""`), used for new forward passes and torch sweeps (`docs/compute_profile.md` "The GPU"). Env: `HF_HOME=<main>/data/hf HF_HUB_OFFLINE=1 HF_HUB_DISABLE_XET=1 METS_RESULTS_DIR=<main>/data/phase12`, plus `METS_REPO=$PWD METS_DATA=<main>/data` from a worktree. Storage: `Mets_hdd_storage` (→ `SSUNG_1TB`; ≤ 80 % full by `df`, yours 12-08), `HDD_1TB/mets_data`. pdfLaTeX `~/.local/bin/pdflatex`.

## Hazards (history: `LESSONS.md`)

- **`../Mets-work` holds `claude/x19g2-1219`**; `x19g2.py` hashes its pass into its records (`meas`); `s4p_u3.py`, `x21f.py`, `x21e.py` hash themselves into their records: an edit stales them. Never edit `c8ps3[pqrtu]_train.py`, `c8pforeign_train.py` or `c8ps3t.py` (hashes in `meta.json`, `wrapper.json` and the read; `c8ps3t.py` was last amended before any record, 243 (c)). A runner that hashes its own source per record (`x19*.py`, `c10_*.py`, `s2.py`) freezes that file until it exits (LESSONS 3, 12-16). Check a queue with `pgrep -f '^bash ./queue_u2'` (anchored: LESSONS 2).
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
