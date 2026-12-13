# C5 M1ab — how much of the parting of identical tokens is there at initialisation? C5 M1u on the early checkpoints (frozen 2026-12-13, before any output)

**Opened 2026-12-13** from `/challenge-pr` rounds 3 and 5 (the chain's open control: is the parting of identical tokens more than a network's generic context mixing?). It is **not X3g** (a duplicate-preserving null for the *energy excess* of C5 M1n/M1l; Blocked 237, the user's) and it does not take that decision: it is a measurement on the same pairs, with a non-circular baseline that needs no rule for "how much they should part": **the same network before training** (Pythia's saved step 0, plus steps 4, 16, 32).
Tier 1, description; nothing registered. Scan: none new. Budget: **1 unit + close-out, one GPU run (≈ 5 GPU-min), no re-runs.** Exit: the statistics below printed, or a known answer refuses.

## Question

C5 M1u measured the same-id pairs' cosine falling 1 → 0.82–0.85 (step 512), 0.55–0.59 (1000), 0.41–0.43 (4000) in the centred frame. **How much of that fall is already there in the untrained network, and how much appears in the first steps of training?**

## Input

`pythia-410m` weight seeds 0, 1, 4 (three weight draws, one pair set; C5 M1u's set P), steps **0, 4, 16, 32, 128** (new; 128 reproduces C5 M1u's records) beside C5 M1u's steps 512, 1000, 4000, 143000 read from its records; the 7 v1 prompts, float32, TF32 off, 25 states, raw and centred frames (as C5 M1u's `one_pass`, reused, not rewritten).

## Statistics (fixed here; per seed, step, frame; pairs pooled over the 7 prompts)

| # | statistic |
|---|---|
| I1 | the median of G^t over P at each state t = 0…24 (the curve) and the final median G^24 at every step 0 … 143000 |
| I2 | **Q_s = (1 − G^24_0) / (1 − G^24_s)** for s ∈ {512, 1000, 4000, 143000}: the share of the step-s fall already present at step 0 (not read when 1 − G^24_s < 0.05) |
| I3 | the first state with median G^t < 0.9 ("early parting"), at steps 0, 4, 16, 32, 128, 512 (none → "does not part") |

**Reading (placed, not calibrated):** I2 per (step, frame): **"mostly present at init"** if Q ≥ 0.5, **"mostly learned"** if Q ≤ 0.2, else **"partly"**; the sentence is the label on ≥ 2 of 3 weight seeds, else "mixed". A headline is stated only where raw and centred agree.

## Known answers (refused otherwise)

| # | check | refuses when |
|---|---|---|
| K1 | raw G^0 of every pair in P equals 1; the pair counts equal C5 M1u's at every prompt | any pair < 1 − 1e-5 at state 0, or a count differs |
| K2 | the step-128 records reproduce C5 M1u's step-128 records (both frames, every state, every pair) | max difference > 1e-5 |
| K3 | records populated: 25 states, finite, G in [−1 − 1e-6, 1 + 1e-6] | any fails |

## Lean (before any output, not a reading)

Centred at step 4000: "mostly learned" 55 %, "partly" 35 %, "mostly present at init" 10 %. Centred at 512: "partly" 45 %, "mostly present" 30 %, "mostly learned" 25 %. An untrained network mixes by random attention and random MLPs of small norm, so I expect the init curve to stay above 0.9 in the raw frame (60 %).

## What it could change

If the init fall is a large share ("mostly present"), M1y's chain at steps ≤ 1000 describes architecture more than learning, and X3g's urgency falls (the generic dynamics already parts them). If it is small ("mostly learned"), the parting is trained structure, but X3g is still needed: an untrained network is a bound on *generic mixing*, not a null for the energy excess (a trained model's context mixing is not an init model's).

## Not covered

Other prompts and models; a duplicate-preserving null for M1n/M1l (X3g); steps between 32 and 128 and between 128 and 512; whether the early checkpoints' pair sets coincide with the later ones (they do: same ids).

## Worth challenging

1. An untrained network is the weakest "generic dynamics" (no attention structure); a *shuffled-context* control on the trained network would be stronger and is not run.
2. G^24 is the post-final-LN state; at init the final LN rescales a near-isotropic state.
3. Q divides by a fall that is small at early steps; "not read" below 0.05.

## No `tools.design_preflight` report

None produced; the evidence before the freeze is K1 and K2 on C5 M1u's own code path (reused). I did not count the pair set at step 0 beforehand (it is the same ids); stated before the freeze, not after.
