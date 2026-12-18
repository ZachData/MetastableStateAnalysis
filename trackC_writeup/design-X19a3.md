# X19a‴ — the flat profile, read (design)

**Opened 2026-12-18 11:40** by the user in session (asked which open §1 rows may run as units, each with its own
design and a rule fixed before output; answer: "X19a‴ flat profile"). From `status-C.md` "X19a′ on one page",
Parked (i). **Frozen at its first commit, before any output** (the pass, the gate and the read come after it).
Tier 1, exploratory, unregistered. Scan: none new (`lit-X19p.md`; a shape-of-spectrum read on stored directions).
**Closed 2026-12-18 13:55 at its budget: "uniform span", 10 of 10 seeds** (`status-C.md` "X19a‴ on one page").
**Budget: 1 unit + close-out.** Exit: the reading below, or the gate refuses, or the known answer fails.

## The question

X19a′ read the turned heads at 410m step 1000 as "a data subspace": they write against PCs 1–10 of the layer's input
and against single tokens. Beside, post hoc: the median a(PC_k) is flat in k (−0.149 … −0.135) while PC variance
falls 0.076 → 0.021, where the variance plant (−β Ĉ + G, matched on a(PC 1)) falls with variance (D −0.078 against the
real −0.003). Is the profile a **uniform span projection** or **variance-weighted**? That choice decides which family
the user's X19c design (undo by replacement) starts from (`EXTENDED_STATE.md` X19c).

## Cells

Pythia-410m at **step 1000**, **seeds 0–9** (seed 0 = `pythia-410m`; 1–9 = `pythia-410m-seed<i>`, on disk), the seven
v1 prompts, the turned heads of each (C10 U1's E2 < 0.5 for that seed and step). One cell per seed; no other step.

## The pass (GPU, `x19a3.py pass`)

X19a′'s measurement unchanged (`x19p_pc.one_prompt`, `head_a`, `directions`): per head and prompt, a(u) for the top-10
PCs, the 200 random directions, the PC variance shares, and the full SVD (for Ĉ) of every layer. **Known answer:**
seed 0's a(PC_1..10) and p(PC_1..10) equal X19a′'s stored record (max |Δ| ≤ 1e-6), else the pass refuses.
Records under `data/trackC/x19a3/2026-12-18/records/` (≈ 0.3 GB a cell; main tree, untracked). The pass runs after
X1c's arms free the GPU.

## The statistic (fixed now)

Per turned head h and prompt p: **b_hp = the least-squares slope of a(PC_k) on ln(var_k), k = 1..10.** The cell's
**B = median over (h, p)** of b. A variance-weighted map writes harder against high-variance PCs, so a(PC_k) is more
negative where ln var is larger: B < 0. A uniform span projection gives B ≈ 0.

Two reference plants per cell, on the same heads, prompts and directions, each M = −β X + G with G a centred Gaussian
rank-64 head (‖G‖_F = 1; X19a′'s `gaussian_head`, drawn per (seed, layer, head)), β set once for the cell by
bisection so the median a(PC 1) equals the real cell's (X19a′'s `match_beta`):

| plant | X | expected B |
|---|---|---|
| span | P Pᵀ, P the top-10 PCs of that prompt and layer | ≈ 0 |
| variance | Ĉ / ‖Ĉ‖_F from the layer's SVD (X19a′'s variance plant) | < 0 |

**λ = (B_real − B_span) / (B_var − B_span)**: 0 at the span plant, 1 at the variance plant. CI: 5000 bootstrap draws
over heads (rows; prompts kept), the same head indices for the real cell and both plants, λ per draw, 2.5 / 97.5 %.

## The rule (per seed, first match wins)

| condition | label |
|---|---|
| the real cell's PC 1 is not targeted (X19a′'s T₁: the bootstrap upper bound of median p(PC 1) > 0.10) | **not targeted** (no shape read) |
| the plants are not separated: the CIs of B_span and B_var overlap | **refused** (the cell cannot resolve shape) |
| λ's CI upper bound < 0.5 | **uniform span** |
| λ's CI lower bound > 0.5 | **variance-weighted** |
| otherwise | **unclear** |

**The reading (across seeds):** among seeds that are neither "not targeted" nor "refused", **"uniform span" if ≥ 2/3
of them read it, "variance-weighted" if ≥ 2/3 read it, "mixed" otherwise**; "too few" if fewer than 5 seeds are read.
Beside (no label moves): λ and B per seed, the median λ over seeds, the spread of B_real over seeds, and step 512 on
seed 0 (stored, real B only; no SVD there, so no plants).

## The gate (before the read; on every seed's own directions)

Fresh Gaussian heads (an independent draw, a different seed), the full rule applied with a **plant in the real
cell's place**:

* the span plant must read **uniform span**; the variance plant **variance-weighted**;
* a G-only head (no X) must read **not targeted**.

A seed whose gate fails is excluded and reported; the reading needs the gate to pass on at least 5 seeds.
**What the gate does not show:** that λ is linear between the plants (a mixed map's λ is not its mixing share), or
that a real map outside the two families places sensibly: it checks the instrument's resolution and its null, not
its bias.

## No `tools.design_preflight` report (argued before the freeze)

The tool reads a statistic against a null band and planted doses. λ has no null band: its two ends are the plants by
construction, and the design's checks stand where the tool's shapes would: (i) **a floor the rule cannot reach**: a
cell whose plants' B overlap is "refused", not read; (ii) **a control at its ceiling / below the null**: the G-only
head must read "not targeted" on every seed's own directions before any shape is read; (iii) **a plant the design
cannot see**: both plants, on independent Gaussian draws, must read their own labels per seed (gate). What none of
these checks is the shape of λ between the ends (Worth challenging 2); a dose series (mixtures) would, and is not run.

## Lean (before any output)

Seed 0 by X19a′'s medians: B_real ≈ −0.01, B_var ≈ −0.06, so λ ≈ 0.2. Across seeds: "uniform span" 55 %,
"mixed" 30 %, "variance-weighted" 10 %, "too few" 5 %.

## Not established by design

One step (1000); one model size; seven prompts; per-prompt PCs (not shared across prompts); two families only (a map
between them reads "unclear", one outside both is not detected); λ is a position between two plants of one β each,
not a mixing share; the turned set is E2's (< 0.5).

## Worth challenging

1. **ln(var) as the x-axis**: the variance plant's a(PC_k) is not linear in ln var; the slope is a summary, and the
   plants calibrate it. The alternative (D, PC 1 against PCs 2–10) already exists and reads the lead only.
2. **0.5 as the bar on λ**: placed, not derived; the plants' own λ are 0 and 1 by construction.
3. **The 2/3 majority** over seeds: placed. Seeds share data and recipe, so they are not independent tests of the
   family; they are run-to-run noise.
