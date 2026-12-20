# Track C — design: C8′ (s3w), F256 / H256 split by m and v (Blocked 251 (b); (s3h) Parked (i))

**Opened 2026-12-20 05:07** on the user's in-session pick ("Blocked 251 (b) or (c)"; read as both, (b) first: the
user to confirm, `state_log.md` "Decided 2026-12-20 05:07"). **Frozen on that opening, the user to confirm** (else
its wording is description written after the runs, which it is anyway: no label is registered). Tier 1, causal,
**description** (as (s3t)). Scan: none new (`lit-C8s.md`; (s3m)'s scan found no paper that swaps one Adam moment
between checkpoints). Budget: **1 unit + close-out: four runs (≈ 2.9 GPU-h) and their records (≈ 16 GPU-min); no
re-runs, no patching.** Exit: the read written, or a check refuses. Trainer `c8ps3w_train.py` and its tests are
**pushed before any update**; the reader `c8ps3w.py` and its tests **before any record**, as (s3t).

## The question

(s3t) put the F-against-G spread (S_G − S_F ≈ 1.96) **mostly in the first moment** (share_m 0.72 [0.67, 0.76]).
(s3h)'s state H keeps the most of E's excess (S_H 3.17, 0.63 of E's) while its carried direction's **MLP** cosine with
A0's own is 0.07 against F's and G's 0.37–0.38 (`status-C.md` "C8′ (s3h)"). So "the pairing is in m" may be a fact
about F and G only. **Is the F-against-H spread (≈ 2.2) in their m too?** Could change whether "the amount through
is the state's m" is a property of the overshoot or of one pair of states.

Why F and H, not G and H: S_H − S_G is +0.23 [0.03, 0.45] (paired), near (s3t)'s re-run gap (0.094) and order R's
re-run noise (11 %), so a split of it would be a split of noise. F–H is the largest spread among the rebuilt states.

## Runs (fixed here; (s3t)'s recipe and loop, sources F256 and H256)

`c8ps3t_train`'s loop, unedited, through `c8ps3w_train.py` (which adds H256 to its sources and these four rows to its
table at call time, as `c8ps3u_train` did; its own sha256 is written beside each run as `wrapper.json`). Order 3 (seed
2), BK_3's recipe (A0's 256, n_micro 512, compiled, bf16 autocast); the optimiser at v's source's whole 256 state with
its m replaced, tensor by tensor, by m's source's (`c8ps3m_train.mix`); step counter 256. Root
`Mets_hdd_storage/c8p/s3w/<run>`. Sources: F256 `…/s3f/F256/state256.pt` (sha256 prefix `1b50632026ff`), H256
`…/s3h/H256/state256.pt` (`f609d5c3ec48`, as (s3h)'s gate recorded it).

| run | weights at start | m at start | v at start | rate (× 1e-3 at update s) | trained | saves | ≈ GPU-min |
|---|---|---|---|---|---|---|---|
| **XFH_3** | A0's 256 | F256's | H256's | 1.58 at 257–272, then 1 | 256 → 352 | 272, 280–352 | 43 |
| **XFH0_3** | A0's 256 | F256's | H256's | 1 | 256 → 352 | 280–352 | 43 |
| **XHF_3** | A0's 256 | H256's | F256's | 1.58 at 257–272, then 1 | 256 → 352 | 272, 280–352 | 43 |
| **XHF0_3** | A0's 256 | H256's | F256's | 1 | 256 → 352 | 280–352 | 43 |

Order: XFH_3, XFH0_3, XHF_3, XHF0_3. Diagonal: S_FF from (s3f)'s read (as (s3t)), S_HH from (s3h)'s read
(`data/trackC/c8p/2026-12-18-s3h/read.json`, sha256 `17a4641d3495…`, key `S.H`).

**Checks (each refuses):** (s3t)'s, unchanged: both sources' sha256 prefixes, step 256, arm name and `done.json`
before the mix; after it every weight equals A0's 256, every m tensor its m source's, every v tensor its v source's,
every step counter 256; each arm and its control share both sources and the two arms take opposite ones; each run's
lr exactly its table's; its saved step-256 weights A0's file bit for bit; `wrapper.json` this wrapper's digest.

## The read (fixed here, before any update)

(s3t)'s, with G replaced by H: records by (n2)'s producer unchanged, S by `c8ps1`'s count at τ 9.61e-05 (1e-4, 3e-4
beside) over 288, 304, 320, 352 per item over `val`'s first 256 items. S_FH = S(XFH − XFH0), S_HF = S(XHF − XHF0);
D = S_HH − S_FF; Δm = ½[(S_HF − S_FF) + (S_HH − S_FH)]; Δv = D − Δm; I = S_HH − S_HF − S_FH + S_FF; **share_m = Δm /
D**, CI from 5000 draws over items (seed 0, the same draws for every quantity). `c8ps3t.summarise` and `describe`
are called unchanged (their F/G slots fed F/H).

**Allowance:** (s3t)'s own re-run gap, |−0.094| / |D| (no new diagonal re-run; S_HH comes from (s3h)'s trainer
`c8pforeign_train`, another code than this loop, as (s3t)'s diagonal did).

**How it is worded (first match; (s3t)'s amended table):** D's CI includes 0 → "no split read"; share_m's CI above
0.5 + a → "the spread between the two foreign states is mostly in their first moment"; below 0.5 − a → "mostly in
their second moment"; above (below) 0.5 by less than a → "leans to the first (second) moment … not separated from run
noise"; otherwise "not separated: m and v each carry part".

**Beside (description):** I with its CI; each cell / S_E; the summary with S_FF from (s3t)'s code-matched re-run
(`S.FF_rerun` of (s3t)'s read); each arm's own swap excess against BK_3; per-state counts; window loss and pre-clip
‖g‖ against XF's, XH's and E's; **the two foreign states' share_m side by side** ((s3t)'s F/G 0.72 and this F/H).

**Lean** (before any update; not a reading): mostly m 40 %, not separated 30 %, mostly v 20 %, no split 10 % (H's MLP
m is nearly orthogonal to A0's own, so its m may not carry H's large S the way G's did).

**Preflight** (`design_preflight`, argued; no `tools.design_preflight` report): the instrument is (s3t)'s whole
(trainer loop, mix, checks, reader's rule) with its outputs known ((s3t)'s share_m 0.72 reproduced by its own records;
S_FF and S_HH pinned by their read records); the new parts are a source and four rows added at call time (tests check
the table, the clash refusals, the root and the wrapper digest) and the reader's F/H relabelling (pure tests on a
planted 2 × 2).

## Not established, by design

One order, one run per cell (run noise taken from (s3t)'s one re-run gap, on F's cell); the diagonal's runs are under
(s3f)'s and (s3h)'s trainers (same recipe, other code); m and v are not independent inside Adam (the update is m / √v),
so "in m" means "this m with this v"; step counter 256's in all four; three foreign states in two 2 × 2s, not a
distribution; F is shared by both splits, so the two share_m values are not independent.

## Worth challenging

1. **F–H, not G–H or all three.** A 3 × 3 (six off-diagonal cells) would read every pair at twice the cost; G–H's
   spread is near the noise floor, so the pair adds little. Rejected for cost.
2. **No new diagonal re-run.** (s3t)'s gap on F's cell (0.094) stands in for run noise; H's diagonal is under another
   trainer. A re-run of XHH under this loop (≈ 1.4 GPU-h) would bound that; it is (c)'s kind of run, not this one's.
3. **share_m against 0.5** stays a placed bar (as (s3t), Worth challenging 4).
