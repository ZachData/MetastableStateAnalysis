# X21 — X20's Parked rows: where the transport goes, and what the turn's block does (thread design)

**Opened 2026-12-18** on the user's "continue from state for a minimum of 10hrs" (STATE "Next": "X20e–g queued";
`docs/EXTENDED_STATE.md` rows X20e, X20f, X20g, blocker "none" for X20f). X20 closed 12-17 at its exit, so its Parked
rows open here as their own thread. Tier 1, exploratory, unregistered; one seed (410m seed 0), as X20.
**Closed 2026-12-18 at its exit (4 of 4 units)**: `status-C.md` "X21 on one page".

## What X20 left (`status-C.md` "X20 on one page")

A turned head's OV map splits into a **re-read block** P_R K (what it writes inside the space it reads; every
eigenvalue, so the repulsive turn) and a **transport block** P_R⊥ K (≈ 85 % of the energy at 1000). For the four 7d
members (L5H2, L7H8, L12H5, L8H6), dropping the transport block costs copying 49–65 %, and dropping the re-read block ≈ 1 %.
Two questions were left: **where the transport block's write goes** (X20f), and **whether the re-read block carries
the token geometry** C10 measures, at matched damage (X20g). X20e (A's term in the token dynamics) was queued beside.

## Thread exit and budget

| | |
|---|---|
| units this thread may run without the user | X20f (below, frozen before its output); X20e once its own section is frozen before its output |
| the user's | X20g's design freeze (it extends X20d's causal arm to a second statistic at matched damage; GPU) |
| budget | **4 units**: X20f, X20e, X20g, close-out. A unit that refuses on a known answer spends its unit |
| exit | each unit read under its own rule or refused with its reason; a one-page "what X21 established" in `status-C.md` |

## X20f: where the transport goes (frozen 2026-12-18 05:50 at `082be226`, before any output)

*Corrected after the first output (12-18 05:56): the freeze time read "06:05", a guess; the commit is 05:50. And a
defect of the rule, found on the first member rows: it compares the classes' excesses in different units (head reads:
summed share above k/(d − 1) over ≈ 300 readers; MLP and unembedding: summed gain above 1 over ≤ 19). The frozen
reading stands on the record; a unit-free comparison (each reader's value relative to its own null mean, Σ (s / s₀ − 1)
and Σ (g − 1)) is reported beside, labelled post hoc.*

**Question.** For each member h (layer l), is its transport block's write read by later components *more than a random
write of the same size would be*, and by which: later heads' value, key or query reads, later MLPs, or the unembedding?

**Frame (S2's, as X20d).** `s2.head_frame(W_O, W_V, γ)`: the residual map is Q K Qᵀ with K = Bq Cqᵀ in the core
coordinates Q (d × 2k, orthonormal, centred). R = col(Cq) is what the head reads; the transport block is
T = K − U_R U_Rᵀ K, and its write in d-space is W_T = Q T (d × 2k), with ‖W_T‖_F = ‖T‖_F.

**Readers** (every component after layer l; Pythia's parallel block reads layer l's write from layer l + 1 on):
- for each head g of layers l + 1 … 23, three read spaces, each k = 64 wide: value col(Π diag(γ_g) W_V,gᵀ), key
  col(Π diag(γ_g) W_K,gᵀ), query col(Π diag(γ_g) W_Q,gᵀ) (γ_g = the layer's input LayerNorm gain; Π centres);
- each later MLP and the unembedding are full rank on the centred space, so for them the statistic is a **read gain**
  ‖W Π diag(γ) W_T‖²_F / (‖W_T‖²_F · ‖W Π diag(γ)‖²_F / (d − 1)), 1 for an isotropic write (W = W_in with the MLP's
  LayerNorm gain; the unembedding with the final LayerNorm's).

**Statistics.** Per head reader: the share s = ‖U_Sᵀ W_T‖²_F / ‖T‖²_F (k/(d − 1) ≈ 0.0626 for an isotropic write).
**Null:** the same T written through a Haar-random centred frame (Q replaced by a random orthonormal d × 2k frame ⊥ 1),
2000 draws, seed `seed_for("X21", "f", member, step)`: per reader its null mean and 99.9th percentile; the read gain's
null likewise. **Beside:** the same for the re-read block (P_R K) and for the whole K; and for every non-member head of
the members' layers (the reference: is a member's transport routed more than a typical head's?).

**Reading (rule, placed).** Per member and step, a reader **receives** the transport when its share exceeds the null's
99.9th percentile. Per member and reader class (value, key, query, MLP, unembedding), the class's **excess** is the
summed share above the null mean over its readers (for MLP and unembedding: gain − 1, summed over layers). The member
reads **"routed to <class>"** for the class with the largest excess if that class has ≥ 1 receiving reader, else
**"not routed beyond a random write"**. The thread's X20f outcome per step: the class most members read (≥ 3 of 4),
else "mixed". Steps 1000 and 4000 (X20d's).

**Known answers (refuse otherwise).** K1: ‖W_T‖_F = ‖T‖_F and W_T + Q (U_R U_Rᵀ K) = Q K to 1e-10 relative. K2: a
reader built from W_T's own top-k left singular vectors has share ≥ its top-k energy fraction (equality), and a
reader orthogonal to it has share 0, both to 1e-10. K3: the null's mean share within 3 standard errors of k/(d − 1).

**Lean (before output).** "Routed to value" 35 % (copying's output is read and re-written: V-composition, Talking
Heads 2406.09519), "routed to key/query" 25 % (copying feeds later attention: K-composition), "routed to MLP" 15 %,
"routed to unembedding" 10 % (a copy head writes the copied token's logit directly), "not routed" or "mixed" 15 %.

**Not covered.** Data: the statistic is on weights only, isotropic in the input (ω's caveat in X20a), and the
LayerNorm scale is folded as its gain only. A reader's share is geometry, not use: X20d's causal arm is what says copying
runs through this block.

**Scan.** X20's of 12-17 covers this unit (`design-X20.md` "Scan": low-rank channels between layers 2406.09519,
read/write subspace overlap 2601.10266, 2408.09503, 2610.20748); none reads where a head's out-of-read-space write lands
against a random write of its size.

**Cost.** CPU minutes, weights only (two snapshots already on disk for X20d). Code `trackC_writeup/x21f.py`, tests
`tests/test_x21f.py`; output `data/trackC/x21/2026-12-18-f/`.

## X20e: A in the token dynamics (frozen 2026-12-18 at this section's commit, before any output)

The math check is done (`tools/math_checks/x20e_token_term.py`, 12-17): A's term in d⟨x_i, x_k⟩ is ⟨x_k, A y_i⟩ +
⟨x_i, A y_k⟩, zero for every pair only when every context is the same multiple of its token, and it grows with mixing
(≈ 0.14 of S's at self-dominated attention, 0.7–0.9 at uniform attention, random weights).

**Question.** On real activations, how large is A's part of the pair rate at the turned heads, against S's, and does
it push same-id pairs apart (C5's parting)?

**Input.** pythia-410m seed 0 at steps **512, 1000, 2000** (the row's window), 4000 beside; the four 7d members; A1a's
7 v1 prompts (C5's). One float32 forward pass per (step, prompt) with hidden states and eager attention.

**Objects.** For member h at layer l: the layer's input x_j (hidden state l), its LayerNorm-normalised form
x̂_j = (x_j − mean)/√(var + ε) (no gain, no bias), the head's attention P (n × n) and the context ŷ_i = Σ_j P_ij x̂_j.
The map M = Q K Qᵀ (S2's frame: Π W_O W_V diag(γ) Π), S = (M + Mᵀ)/2, A = (M − Mᵀ)/2. Over pairs i < k with i ≥ 1
(position 0 left out): s_ik = ⟨x̂_k, S ŷ_i⟩ + ⟨x̂_i, S ŷ_k⟩ and a_ik = ⟨x̂_k, A ŷ_i⟩ + ⟨x̂_i, A ŷ_k⟩. This linearises
the head's write; LayerNorm's Jacobian, the other heads and the MLPs are left out (the check's fence).

**Statistics.** Per (member, prompt, step): r = ‖a‖₂ / ‖s‖₂ over all pairs; r_same over same-id pairs (C5's: equal
token ids, i < k); and the signed same-id push m = mean(a_ik) / mean(|s_ik|) over same-id pairs (negative: A moves
identical tokens apart). Beside: each token's self-weight P_ii and cos(ŷ_i, x̂_i), the diagonal a_ii / s_ii.

**Reading (rule, placed).** Per step, R = the median of r over (member, prompt): **"A's part is small"** if R < 0.2,
**"comparable"** if R > 0.5, **"intermediate"** otherwise. The thread's X20e outcome is the label at **1000** (the
turn), with 512 and 2000 beside. Beside, not counted: R_same, and m's median with a percentile bootstrap over the 7
prompts (2000 draws, seed `seed_for("X21", "e", step)`): "A parts same-id pairs" if its interval lies wholly below 0.

**Known answers (refuse otherwise).** K1: s + a equals the full rate ⟨x̂_k, M ŷ_i⟩ + ⟨x̂_i, M ŷ_k⟩ to 1e-10 relative to
‖s‖ (float64). K2: with ŷ_i := x̂_i (no mixing), every a_ik = 0 to 1e-10 relative to ‖s‖. K3: Q K Qᵀ equals
Π W_O,h W_V,h diag(γ) Π computed directly, to 1e-10 relative.

**Lean (before output).** The members copy, so their contexts sit on earlier tokens far from their own: "comparable"
45 %, "intermediate" 40 %, "small" 15 %. A parting push on same-id pairs: 50 / 50.

**Not covered.** The nonlinear dynamics (LayerNorm, MLPs, other heads); the actual displacement of pairs (C5 measured
that); other heads and seeds.

**Cost.** ≈ 5 GPU-min. Code `trackC_writeup/x21e.py`, tests `tests/test_x21e.py`; output `data/trackC/x21/2026-12-18-e/`.

## X20g: the turn's block and the token geometry (the user's freeze)

X20d's two edits read on C10's energy statistic instead of copying, at matched damage. Proposed after X20f.

**Frozen 2026-12-18 06:32 by the user** (Blocked 246, "Freeze as proposed", in session): D1 (c), D2 (a), D3 (b), D4 (b),
D5 (b). **The rule, written at the freeze, before any arm's output:** per arm and step, V's label is S2's against the
arm's matched controls (`s2.cell` → "lower" / "higher" than every one, else "as its controls"; R1's text, displacement
beside); an arm **moves V** if it reads "lower" or "higher". Per step: **"the energy break needs the re-read block"** if
arm `out` moves V and arm `in` does not; "**… the transport block**" the reverse; "**both**"; else "**neither, beyond
damage**". X20g's reading is the label at **1000**; 512 and 4000 beside. P (the parting) is read the same way, beside,
not counted. X20f's record becomes **"refused: its rule mixes units"** (D5 (b)); its page keeps the numbers.

**Proposed 2026-12-18 06:08 (not frozen; the freeze is the user's).** X20d's arms unchanged (drop the transport block
P_R⊥ K; drop the re-read block P_R K; the four 7d members; 20 damage-matched random edits per arm, C10 U4's `run_arm`,
±10 % on v1 NLL, ≥ 15 matched or refuse). New readouts, from the same passes:

| decision | options | recommend |
|---|---|---|
| D1 the statistic | (a) S2's V (the energy break's violations on v1's 7 prompts); (b) C5's same-id parting (centred G²⁴ on v1's same-id pairs, X3g's); (c) both, V counted, parting beside | **(c)** |
| D2 the rule | (a) S2's labeller: "lower"/"higher" than every matched control, else "as its controls"; (b) a percentile band (below the 5th) | **(a)**, as X20d |
| D3 steps | (a) 1000 and 4000 (X20d's); (b) + 512 (the energy break's window, members half turned) | **(b)**: the break dates 128–512 |
| D4 the sibling (X20f Parked (i)) | (a) also drop only the transport's projection on later heads' key reads (copying, G); (b) not now | **(b)**: X20f named no class |

**Found 12-18 06:22, before any freeze: V at 1000 and 4000 already exists, unread.** S2's pass records V (and G, D,
NLL) for every configuration, so X20d's records `data/trackC/x20/2026-12-17-d/x20d_{1000,4000}.json` hold V for both
arms and all their damage-matched controls. X20d's `readings.json` even holds S2's V label per arm (`u4.read_cell`,
written but never printed or put on the page, which says "S2's G only"). I listed the keys only, not the values;
whether the 12-17 session opened them is not recorded. So: D1 (a) at 1000 and 4000 is a re-read of recorded passes (no
GPU), and the freeze must come before anyone opens those fields. The parting (D1 (b)) is not recorded: it needs a new
pass with hidden states at every configuration. Step 512 (D3 (b)) needs a new run of everything.

**Harness and calibration gate, before the freeze (12-18 06:29; no arm run).** Code `trackC_writeup/x21g.py`
(`b483cda5`; `run` and `read` refuse until this section has a "**Frozen" line). It adds P to S2's pass: the median over
v1's same-id pairs (10657, pooled over the 7 prompts) of 1 − cos at hidden state 24, the cloud centred over tokens.
Gate at 1000 (`data/trackC/x21/2026-12-18-g/gate_1000.json`, 48156265402d), X20d's gate draws: wiring and base V
(56 = panel) pass; G's gate passes as X20d's (members zeroed 3.40 against 20 matched controls ≥ 6.28; 5 / 5 null draws
"as its controls"); **P's null side passes** (5 / 5 null draws "as its controls", P 0.445–0.458 against the controls'
0.440–0.465), and **P sees the planted effect**: the members zeroed read P 0.391, "lower" than every control
(displacement "less"). Beside: base P (0.439) sits just below the controls' minimum, so damage-matched random edits part
identical tokens slightly *more* than the base; an arm's "higher" needs reading against that. If frozen, X20g runs
≈ 3 × 2 GPU-min (42 configurations a step; the gate's 27 took 65 s).

**Note 07:00 (after X20g's output; `/challenge-pr` round 2 on #488, finding 2).** The calibration gate above checked
G's and P's null sides, not V's, though V is the counted statistic and its null draws were in the same record: V
61, 59, 57, 59, 62 against controls 60–66, so 3 of 5 read "lower" and V's null fails G's bar. Blocked 248.

Known answers as X20d's (the hook reproduces the model at 1e-6 relative; the zeroed members read G "lower"). Lean, if
frozen as recommended: re-read block "as its controls" on V (it carries ≈ 1 % of copying and ≈ 15 % of K's energy)
55 %; "lower" 30 %. Cost ≈ 6 GPU-min (measured at the gate).

## Preflight (argued, not run; **written 2026-12-18 06:25, after X20f's and X20e's output**)

No `tools.design_preflight` report was run, and this section was missing at both freezes (the lint's rule 13 found it
at check.sh; `LESSONS.md` 6, 12-18). Argued now, after output, and marked so:

- **X20f.** The null is in the run (2000 Haar frames per member), so "receives" has a floor (the 99.9th percentile)
  and no band nearly everything leaves (the null's own shares sit inside it by construction). What a preflight would
  have caught, and this design did not test, is **whether the rule names the class it is given**: one plant per class
  (a write placed in that class's read space, at the member's norm) should read "routed to <class>". The unit-mixing
  defect (shares against gains, summed over unequal reader counts) is the shape such a plant check finds. Not run.
- **X20e.** The bands (0.2, 0.5) lie inside the range the math check's random weights reach (0.14 at
  self-dominated attention, 0.7–0.9 at uniform), so each label is reachable; there is no null distribution of R on
  real activations, so the bands are placed, not calibrated (`status-C.md` "X21 X20e", not established (d)).
- **X20g** (proposed): its arms and controls are X20d's, whose preflight is argued in `design-X20.md` "Preflight".
