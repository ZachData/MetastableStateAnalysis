# STATE — read this first, and only this, to start

**Last updated:** 2026-12-16 05:50 (your "continue from state for a minimum of 8hrs", from 04:58: X19 opened; X19a, X19b, X19g read, X19f gated and blocked (240); PR #485). **Overwrite this line.**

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
| Active | Nothing running (05:50). **X19, why the OV turn happens** (`trackC_writeup/design-X19.md`; budget 5 units, 3 read + 1 gated). **Closed 12-16:** **X19a**: H1 ("subtract the context's mean") gets 1 of 3 checks, so it is not X19c's lead; post hoc, the turned heads map the cloud's top principal direction against itself (p 0.0–0.015 at 512–1000), which may be what any learned repulsion gives (#485 review): untested against other data directions. **X19b**: attention's write at layers 3–6 points slightly against each token's own context at 256–4000 (3 of 3 seeds, cos ≈ −0.05), **for any pair, not only identical tokens**; fades by 143000; the sign every hypothesis predicts there, so it does not favour H1. **X19g**: the four members' specific share of copying peaks at 8000 (−2.9 %) and is gone by 16000, **after** they mostly turned back. **X19f**: gate failed, not read (240). All in `status-C.md` "X19a/b/g on one page", "X19f" |
| Next | S4′ U3 once you decide 234; X19f once you decide 240; then `docs/EXTENDED_STATE.md` §1 (X19a′ the top-PC reading, X19g′ the members one at a time) |
| Last closed | 12-15's (C10 U4, X5b, C8′ (s3m), U3): `docs/state_log.md` "Active row, moved 2026-12-16 05:50" |
| Paused / closed | 1d paused; 1e, Phase 10, Tracks N, T, S closed (`docs/state_log.md`) |

## Blocked on the user

*Open items only, one line each; full texts in `docs/state_log.md` (decided items, and the pre-rewrite copy). Numbers stay stable.*

- 2, 5, 6, 7, 9, 11, 12, 19, 40, 78, 158, 163–165, 215, 220–223, 226: older, still yours; moved to `docs/EXTENDED_STATE.md` §5 on 12-12.
- 231. **C10 after U2:** (a) and (d) **taken on your "continue" as recommended (C10 U2, closed; confirm)**. (c) **run as C10 U3 (frozen by you, closed 12-15; 238)**. Open: (b) L3 under another readability rule (post hoc; a paired bootstrap, #478 review 3); (e) F½'s dip at 384 (half-rate flat dips about as deep as A0, earlier; post hoc, U2 Parked).
- 238, 239 decided by you 12-15 (C10 X5b beside U4; U4 frozen with single layers): `state_log.md` "Decided 2026-12-15 16:30".
- 234. **S4′'s 0.1 induction floor** reads Tu4 plain s0's weak head (0.066) as "no rise" (s1: 0.165, a rise); Q5′ ("either clause") and U3's Qc′ lean on it. Amend it after one run? (a) keep, describe beside; (b) amend post hoc. **Recommend (a).**
- 235. **S4′'s stability rule on Hapax:** Tu4 hapax s0 is "unstable" on plain held-out loss (12.5 %) and on its own kept targets too (7.1 %; `status-S.md`), so it leaves Q2′; 2 such seeds → a retrain at lr 3e-4. (a) keep the rule; (b) read each arm's own objective (same answer on s0). **Recommend (a).**
- 236. **S4′ Q2′ reads "not asked" on every transition** if its Hapax precondition holds: each of t0–t3 lacks a read rise on a stable run, and Hapax s2 is stable, so no retrain (`status-S.md` "Confound"). (a) as frozen, the paired differences beside; (c) Q2′ on the read rises as description (needs a "no rise" rule: t1 Hapax earlier, t2 later). **Recommend (a).**
- 237. **C5's X3g** (`docs/EXTENDED_STATE.md`): a duplicate-preserving null, to say whether same-id parting exceeds generic context mixing; needs a rule for how much they part under a generic dynamics (a naive copy holds cosine 1). (a) design it as a unit; (b) drop it. **Recommend (a), before more mechanism units.**
- 240. **X19f's gate failed its null check** (7 of 10, rule ≥ 8): against its 20 fixed reference draws "away" fires 18.5 %, "toward the turn" 3.5 % (200 null draws; no state read). (a) amend (f1) to the 200-draw null's 2.5 / 97.5 % quantiles, normalise by u's V and O parts (#485 review 4), and read; (b) read as frozen, "away" flagged; (c) close refused. **Recommend (a).**
- 232. **After C8′ (s3v):** (d) and (a) taken on your "continue" ((s3d) momentum-led; (s3f) 0.19, (s3g) 0.59: **confirm**); **(b) taken by you 12-15, read as (s3m): "in the first moment"** (four runs, 2.9 GPU-h, not the 1.5 quoted: flat controls, LESSONS 1). Full text: `state_log.md` "Moved 2026-12-15 15:00".

## Open PRs and branches

#483 and #484 (12-15) are open; **this session's `claude/x19-1216`** (`Mets-work`, PR #485) branches from #484's tip, so it carries both: **merge only the newest (#485)**. Worktrees on disk: `Mets-work`, `Mets-docs`. Merged branches deletable (yours): list in `state_log.md` 2026-12-09 21:55. `./scripts/status.sh` prints CI, smoke and PRs.

## Where things stand (one line each)

- Queue beyond this week, uncapped: `docs/EXTENDED_STATE.md`. Plan and why: `docs/ROADMAP.md` (Tracks A / B / C, §8 candidates, §10 decisions).
- Overview page (warmup thread): https://claude.ai/artifact/TA1LKXPqxiK8aBTPTYazuJ
- The two "repulsive phases" defined (12-11): https://claude.ai/artifact/3g4FFjpQAiZCVrYTCWpKSu
- The C5 chain (12-13): https://claude.ai/artifact/SksUL1X24Kk5dADJqbaTtA
- Prompt library, length or text (12-13): https://claude.ai/artifact/1wo9GNYkUEPq8mRjiku4eV
- C10 U3, undoing the OV turn (12-15): https://claude.ai/artifact/NgMDFwy67HaTc3fr7XzpSs
- X19, why the OV turn happens (12-16): https://claude.ai/artifact/1uAPhjkM7s2yKEETgzNaQn
- Registry: 52 entries; one adjudication (P-A5); P-SCH1–12 scored in their notes (5 held, 7 failed); `claims/EVALUABILITY.md`; CLAIM-C withdrawn 2026-11-01.
- Mutation testing: scores and reasons in `docs/state_log.md` "Mutation testing, per module" and the slimming entry of 2026-12-09.
- Cards `docs/PHASES.md`; literature `docs/lit_ledger.md`; cost `docs/cost_log.md`.
- `results/p2d_pilot` (main tree) is quarantined: do not open.

## Machine

Local box, `/run/media/system/WDS_500`: conda `mets` (`miniforge3/envs/mets/bin/python`); an RTX 3080 the scripts hide (`CUDA_VISIBLE_DEVICES=""`), used for new forward passes and torch sweeps (`docs/compute_profile.md` "The GPU"). Env: `HF_HOME=<main>/data/hf HF_HUB_OFFLINE=1 HF_HUB_DISABLE_XET=1 METS_RESULTS_DIR=<main>/data/phase12`, plus `METS_REPO=$PWD METS_DATA=<main>/data` from a worktree. Storage: `Mets_hdd_storage` (→ `SSUNG_1TB`; ≤ 80 % full by `df`, yours 12-08), `HDD_1TB/mets_data`. pdfLaTeX `~/.local/bin/pdflatex`.

## Hazards (history: `LESSONS.md`)

- **`../Mets-work` holds `claude/x19-1216`**. A runner that hashes its own source per record (`x19*.py`, `c10_*.py`, `s2.py`) freezes that file until it exits (LESSONS 3, 12-16). Check a queue with `pgrep -f '^bash ./queue_u2'` (anchored: LESSONS 2).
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
