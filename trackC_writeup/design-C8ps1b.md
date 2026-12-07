# Track C — design: C8′ (s1′b), (s1)'s weight patching on the smaller early arm BKM_3

**Opened 2026-12-07** on the user's "continue on state for 5hrs" (STATE Blocked 226 (e), recommended
(s1′b) after (s2′)). Claude's pick, the user's to overrule. Tier 1, description of an intervention on
saved weights (no training). Scan: `lit-C8s.md` (as (s1); no new id). Code `c8ps1b.py`, a wrapper
that runs (s1)'s `c8ps1.py` unchanged with the arm swapped, plus (s1′a)'s six-MLP partition from
`c8ps3.spec_p` (tested in `tests/test_trackC_c8ps1b.py`). **This design is pushed before any hybrid's
forward pass.**

## What it is for

(s1) found BKd158_3's excess (1.58, S 5.00 per item) carried by the MLPs (P_M "concentrated in MLP",
σ 0.80, ν 1.01) and by no single block (P_L "mixed"); (s1′a) found the six MLPs "jointly needed"
(blocks 0 and 1 each ν ≥ 0.5). (s1)'s Worth challenging 1: a smaller dose may live elsewhere.
BKM_3 (1.4227 over 257–272, the same order and twin; S 0.53, ten times smaller; its re-run gives
0.61, (p⁵)) is the M arm of the paper's pair. Same question, same rule: where does *its* excess live?

## What changes from (s1), and nothing else

| | (s1) | (s1′b) |
|---|---|---|
| A (arm) | BKd158_3, `c8p/p/BKd158_3` | **BKM_3, `c8p/n2/BKM_3`** |
| A's stored records | (p) `2026-12-06-p/records` | **(n2) `2026-12-06-n2/records/BKM_3`** (the wrapper's `stored`) |
| A's pinned S | (p)'s reading, sha `39d72f9dc72f` | the same file (it pins BKM_3's S) |
| B (twin), states, items, τ, forward path, builder, rules, thresholds, bootstrap | | unchanged (`c8ps1`'s constants and functions) |
| partitions | P_L, P_M, P_b\* | **P_M, P (the six MLPs, M0 … M5, (s1′a)'s), P_L**; no P_b\* |

P_b\* is dropped: it exists to split the block (s1)'s P_L picks, and (s1)'s P_L was "mixed", so
the block it splits is not the excess's home. P (six MLPs) replaces it, since (s1′a) is where (s1)'s
localisation ended. Order of runs: `ka`, then P_M and P, then P_L (the GPU time is ≈ 2 h by (s1)'s
rate, 18 groups × 2 directions × 4 states; all three are run and read whatever P_M reads).

The wrapper sets `c8ps1.ARM = "BKM_3"`, `c8ps1.A_ROOT` to its run, and `c8ps1.code_sha` to the hash
of `c8ps1.py` and `c8ps1b.py` together (so (s1)'s records never mix with these), adds the
partition "P" to `c8ps1.spec`, and points `c8ps1.stored` at (n2)'s records for both A and B.
*(Added before any hybrid: the first `ka` stopped at its first comparison, BKM_3's records being
(n2)'s, not (p)'s as this table first said.)* Records go to a new directory `data/trackC/c8p/2026-12-07-s1b`.

## The read (fixed here; (s1)'s, verbatim)

Per item, at each τ: S_h = Σ_s [count_h(s) − count_B(s)] over 288, 304, 320, 352; σ_G = mean S_in(G)
/ mean S_A, ν_G = 1 − mean S_out(G) / mean S_A, bootstrap CIs (2000, seed 0). **R_loc** per partition
at τ 9.61e-05: a check failed → descriptive; exactly one G with σ ≥ 0.5 and ν ≥ 0.5 → "concentrated
in G"; else two or more with ν ≥ 0.5 → "jointly needed"; else every σ, ν < 0.5 → "spread"; else
"mixed". A cell whose CI crosses 0.5 is *marginal* beside the label; the label stands.

**Checks** ((s1)'s 1–4): the builder (in(all) = A, in(none) = B, groups disjoint and covering); the
known answer (this forward path on A and B at 288 reproduces (p)'s and (n2)'s stored e1c for the
first 8 items to 1e-5 relative); the qkv split; **S_A re-derived equals (p)'s pinned S for BKM_3** at
every item and τ.

**The comparison with (s1) (beside, no label):** σ and ν per group, BKM_3 against BKd158_3, on P_M,
P and P_L; the per-transition excess; ‖A_G − B_G‖ per group (BKM_3's step is smaller).

**Seen before.** BKM_3's S (0.53) and its re-run's (0.61); (s1)'s and (s1′a)'s reads on BKd158_3.
Not seen: any hybrid or per-group distance of BKM_3.

**Lean:** P_M "concentrated in MLP" ≈ 50 % (as (s1)), "jointly needed" or "mixed" ≈ 35 %, "spread"
≈ 15 %; the CIs will be ≈ 3× wider than (s1)'s (S ten times smaller over the same 256 items), so
"marginal" marks are likely. P: "jointly needed" ≈ 40 %.

**Exit and budget:** R_loc on P_M, P and P_L; 1 unit with the close-out; ≈ 2 GPU-h of forward passes.

**Not established by design:** as (s1): where the excess is carried at s, not how it got there; one
arm at one smaller dose; interactions beyond one group. A smaller S makes the shares noisier: a
"different home" at 1.4227 would need its CIs clear of (s1)'s point estimates to be read as one.

## Worth challenging

1. **A wrapper with monkeypatched module globals**, not a parametrised `c8ps1.py`: editing (s1)'s file
   would change its hash and orphan (s1)'s records; the wrapper keeps (s1)'s code byte-identical.
2. **P_b\* dropped, P added.**
3. **BKM_3 rather than BKd146_3** (1.4640, S 0.99): BKM_3 is the paper's pair's arm and has a
   re-run, so its S's spread is known.
4. **No `tools.design_preflight` report** (as (s1)): the rule is (s1)'s, unchanged; no planted effect
   at this S was run through it before freezing.
