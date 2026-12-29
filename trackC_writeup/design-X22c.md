# X22 stage B's two leftovers: a control that projects (X4), and what the output matrices' rank-one changes write

**Frozen 2026-12-29, before any output of either part.** Tier 1; nothing registered. The thread closed at its budget of
3 units (`design-X22a.md`); this one unit is the user's extension (12-29 pick "Init/transport leftovers",
`docs/state_log.md`). Weights and CPU forward passes on `pythia-410m` seeds 3, 8 (counted) and 9 (beside), steps 0, 4, 8.

## Part 1 · X4 again

**Seen already** (`status-C.md` "X22 stage B"): V of step 8 with the shared vector û projected out is 1, 2, 2 on seeds
3, 8, 9 against V₄ = 5, 5, 4; the old control (a random vector of the component's length per token) returned 1, 5, 7
and was badly built. **So each word below is already fixed by the control alone.** A random direction carries about
1/32 of a token in 1024 dimensions, so removing it should change nothing: expected words "not hidden" (seed 3) and
"partly" (seed 8), overall "mixed". What the unit buys is a reading where there was "no reading".

| variant of step 8's states | what |
|---|---|
| control R | every token's component along one random unit vector ⊥ û, shared, removed; 20 draws; the **median** V counts, the maximum is printed |
| control P | (beside, not in the word) each state's largest principal direction ⊥ û removed, with the share it took: the largest one-direction removal available that is not û |

Word per seed, as `design-X22b.md` with R as the control: "no reading" if R's median V ≥ ⌈V₄/2⌉; else "hidden by the
shared vector" if projected V ≥ ⌈V₄/2⌉; "not hidden" if ≤ 1; else "partly". The planted check of `design-X22b.md`
(a shared vector added at step 4) is kept and refuses. **Lean:** "mixed" 0.9.

## Part 2 · which directions the writers' rank-one changes write

X5: the output matrices' (attention-out, MLP-out) rank-one changes from step 0 to 8 remove the falls. For each of the
48 matrices take v, the unit **output** (residual-stream) direction of the top singular component of ΔW. The theory
(`docs/EARLY_STEPS.md` D1) says Adam's sign steps make v = s/√d with s a vector of ±1, the same for every block.

| number | what | random unit vectors give |
|---|---|---|
| A | median over the 48 of \|cos(v, ē)\|, ē the top singular direction of the 48 stacked | about 0.15–0.2 |
| B | median \|cos(v, û)\|, û the unit sum of the writers' **bias** changes (X4's û) | about 0.025 |
| C | median \|cos(v, sign v)\| | √(2/π) = 0.80 (Gaussian entries); a ±1 vector gives 1 |

| word (per seed) | rule |
|---|---|
| **one direction** | A ≥ 0.9 |
| one direction, **the bias one** | A ≥ 0.9 and B ≥ 0.9 |
| not one direction | A < 0.9 |

"**and a sign vector**" is added if C ≥ 0.95. Overall: the word seeds 3 and 8 share, else "mixed". Beside, no word:
the same by writer type and by depth, and û's own C.

**Known answers (refuse):** 48 copies of one ±1 vector give A = B = C = 1; 48 random vectors give A < 0.5, B < 0.2 and
C within 0.02 of 0.80. **Lean (placed now):** one direction, the bias one 0.6; sign vector 0.5.

## Cannot say

Anything about why that direction removes falls, about other seeds' step 0, or about 70m.

## Preflight

`tools.design_preflight` omitted, argued: fixed thresholds on per-seed descriptive numbers of weights and on fall
counts, with no resampling distribution; the chance levels are stated per number above.

**Tried before the freeze:** nothing on these weights. The projected counts of part 1 are seen (above).

## After the read (2026-12-29, CodeRabbit on #497)

- "V₄ = 5, 5, 4" above is wrong for seed 3: it is **8** (`design-X22b.md`), so its control bar was 4, not 3. The code
  recomputes V₄, so no reading moves.
- Control P removes each state's largest **centred-variance** direction orthogonal to û, not the largest removal: a
  mean shared across tokens is not counted.
- "By writer type and by depth": A, B and C were computed by writer type only. By depth, only the per-matrix cosines
  exist, in groups chosen after the read.
