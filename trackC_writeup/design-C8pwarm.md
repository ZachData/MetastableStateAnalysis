# Track C — design: C8′ (warm), the normal-warmup continuation BKO against the twin B_K (order 1)

**Opened 2026-12-08** on the user's request (same session as (s1′c), (s1′d)). Tier 1, **post hoc,
descriptive only: no rule, no label.** Forward passes only, no training. **Pushed before any BKO
record.**

## What it is for

C8′ (o′) read the order-1 arms (B_K↑, BKM, BKL …) as excess over B_K, their no-overshoot twin
(A0's 256, flat at the peak 1e-3). BKO is the same start (A0's saved 256 weights, the same rebuilt
Adam moments, `a0r/A0/resume.pt`), on the same order, at **A0's own warmup rate** (`lr_pythia`:
1.79e-4 at 257, 2.68e-4 at 384, from its `train_log.jsonl`), 256 → 384 (`c4pdf_bk.py`; `status-C.md`
"C4′ (d)+(f) U3b"). It has never been read on library `val`'s first 256 prompts. Question: does the
run that keeps the normal schedule show any excess over the twin at the arms' offsets?

**Checked against the tree (2026-12-08):** `HDD_1TB/mets_data/c4pdf/BKO/meta.json`: init A0 at 256,
saved weights, moments from `a0r/A0/resume.pt` (B_K's the same), rate `lr_pythia`, 128 logged updates
to 384; checkpoints at 288, 304, 320, 352 populated (281.7 MB each). B_K's records:
`data/trackC/c8p/2026-12-06-op/records/BK/`, 256 items at 280–384, producer `c8pop` code
`85baf378a0da` (today's hash too) and deps equal to today's; (o′)'s reading sha `71ff858f0daf`.

## The family (fixed here, before any output)

- Per item, at steps 288, 304, 320, 352 (offsets +32, +48, +64, +96 from 256), at τ 9.61e-05 (also
  1e-4 and 3e-4, as (o′)): BKO's outside count, B_K's, and BKO − B_K.
- **S_warm** per item = Σ over the four states of (BKO − B_K); its mean and a sign-flip p
  (`c8po_rules.sign_cell`, as (o′)'s `c8pop_rules` uses it: `c8pm_rules.sign_flip_mc`, its N and seed);
  the same per offset, beside.
- Nothing else is computed from BKO's records.

**No rule.** Lean: BKO ≈ B_K or below (no transient, as rule K's reading of the warmup arm: a lower
rate than the twin's from 257 on, and no overshoot).

## How

`c8pwarm.py`, using `c8pop`'s producer unchanged (`c8pop._record`: `c8pm.states_text` + `c2_dose.record`,
the same `cm._setup`, float32 weights, the same tokenizer and `val` prefix); BKO's records carry
`c8pop`'s code hash, as B_K's do.

1. **Known answer, refusing:** re-make B_K at 288 on all 256 items with this command's forward path and
   require equality with the stored BK record: ids exactly and **max rel err 0.0** on e1c.
2. BKO's provenance check (meta, log to 384, states present), then its records at 288, 304, 320, 352 to
   `data/trackC/c8p/2026-12-08-warm/records/BKO/`; the first record opened and checked populated.
3. Read: the family above, `reading.json` with its sha256, the re-run command, and, for the overview
   page, each run's logged lr per update (B_K, B_K↑, BKM, BKL, BKO) read from their training logs.

**Beside (no computation from BKO):** order 1's excesses over B_K from (o′) (`71ff858f0daf`
`beside.excess_per_offset`): B_K↑ 1.25 / 0.43 / 0.31 / 0.64, BKM 0.32 / 0.09 / 0.07 / 0.20, BKL −0.01 /
0.02 / 0.01 / 0.02 (BKL at its own offsets from 288: steps 320, 336, 352, 384).

**Not established by design:** anything causal; one run; one order; a lower rate than the twin's is
not "no overshoot at the twin's rate".

## (warm′), added 2026-12-08 after `/challenge-pr` on #474 (findings 2 and 4), before its output

**Why.** BKO's count is flat at ≈ 0.13 while B_K's climbs from 0.03 to 0.09. Either the restart starts
near 0.13 and B_K drops below it after its jump to the peak, then recovers (the twin's "age" rise
would then be partly recovery, which bears on Blocked 225's draft), or BKO rose to 0.13.
**What.** The restart's start state, `c4pdf/BK/ckpt/step256` (byte-identical to BKO's step256, sha256
`9e627abee864…`; `a0r/A0/ckpt/step256` is another file and is not read), on the same 256 items by the
same producer (`c8pop._record`), labelled `S256`, to `2026-12-08-warm/records/S256/`; its count per
item at the three τ, beside BKO's and B_K's at 288–352. **Descriptive, no rule.** Lean: ≈ 0.13 (the
restart starts at BKO's level), 60 %. Code `c8pwarm_anchor.py` (a separate module, so `c8pwarm`'s
hash and its `ka.json` stay valid); the known answer is (warm)'s `ka.json` (same producer, same code). *Added after its first read
(post hoc, descriptive):* a per-item sign-flip cell for B_K − start and BKO − start at each offset, and for BK_R and BK_3 (the
other orders' twins, same start file, stored records) − start.

## (warm″), added 2026-12-08 after (warm′)'s read, before its output

**Why.** Every twin dips below the shared start for 64 updates and every arm is scored against a twin,
so an excess over the twin mixes the arm's own drops with the twin's dip. Blocked 225's revised text
needs the arms against the start itself. **Inputs.** All twelve arms (order 1: BKup, BKD, BKM, BKX,
BKL; order R: BKR, BKM_R, BKX_R, BKL_R; order 3: BKup_3, BKM_3, BKL_3) saved a byte-identical
`step256` (sha256 `9e627abee864…`, checked per arm in code), so (warm′)'s S256 counts are each arm's
start. Arm counts by the readers' own paths (`c8po.producers`/`c8po.counts` with the stored six-state
S re-derived, as (o′) and (o″) do; `c8pn2.counts3` for order 3). **Family (descriptive, no rule):**
per arm, per read state, the per-item arm − start, its mean and sign-flip cell (`c8po_rules.sign_cell`),
at the three τ; headline τ 9.61e-05. **Lean (60 %):** the large early arms (BKup, BKD, BKR, BKup_3)
above the start at their first two states; BKM, BKX, BKM_R, BKX_R, BKM_3 not told from the start
after their first state; the late arms not above it. Code `c8pwarm_arms.py` (new module).

## Worth challenging

1. **The twin is B_K, flat at the peak**, while BKO runs at ≈ 0.2–0.27 of it: BKO − B_K mixes "no
   transient" with "a lower rate throughout"; a below-zero excess is expected from the rate alone.
2. **Known answer at 288 only**, on all 256 items rather than (o′)'s 8 items on BKL's six states:
   the producer is the same function, so one state of the twin is the direct test.
