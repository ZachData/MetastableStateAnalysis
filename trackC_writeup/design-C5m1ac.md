# C5 M1ac — is the parting of identical tokens before the energy break, or with it? C5 M1u at step 256 (frozen 2026-12-13, before any code or output)

**Opened 2026-12-13** from C5 M1ab's Parked (the onset is "between steps 128 and 512", the checkpoint window of the energy break; step 256 is the only cached checkpoint in it; Pythia saves 128, 256, 512). Tier 1, description; nothing registered; not X3g. Scan: none new.
Budget: **1 unit + close-out, one GPU run (≈ 1 GPU-min), no re-runs.** Exit: the statistics below printed, or a known answer refuses.

## Question

C5 M1x dated the energy break at **512** (E_β has not fallen by 256, and falls at 512) on all ten seeds at β 3.5 and 5. C5 M1ab found the same-id pairs unparted through step 128 (centred G^24 0.992–0.993) and parted at 512 (0.82–0.85). **At step 256, are they already parted (before the break), still not (with or after it), or part way?**

## Input

`pythia-410m` weight seeds 0, 1, 4 (one pair set; C5 M1u's P), step **256** (new), beside the records of steps 128 and 512 (C5 M1u's); the 7 v1 prompts, float32, TF32 off, raw and centred frames, C5 M1u's `one_pass` reused.

## Statistic (fixed here; per seed, frame; pairs pooled over the 7 prompts)

The statistic is **F = (1 − G^24_256) / (1 − G^24_512)**, the share of step 512's fall already present at 256, with G^24 the median same-id cosine at state 24 (G^24_128 reported beside). Label (placed, not calibrated): **"with or after the break"** if F ≤ 0.1; **"before the break"** if F ≥ 0.5; else **"part way"**; the sentence is the label on ≥ 2 of 3 weight seeds, else "mixed"; a headline only where raw and centred agree. Beside: the first state with median G^t < 0.9 at 256 (as C5 M1ab's I3).

## Known answers (refused otherwise)

| # | check | refuses when |
|---|---|---|
| K1 | raw G^0 of every pair equals 1; the pair set and ids equal C5 M1u's | any pair < 1 − 1e-5, or a set differs |
| K2 | a re-pass of step 128 for seed 0 (one prompt) reproduces C5 M1u's record | max difference > 1e-5 |
| K3 | records populated (25 states, finite, |G| ≤ 1 + 1e-6); the fall at 512 exceeds 0.05 (else F is "not read") | any fails |

## Lean (before any output, not a reading)

"part way" 45 %, "with or after the break" 35 %, "before the break" 20 %.

## What it could change

"With or after" would put the parting in the same 256–512 interval as the energy break (and C5 M1l/M1r's localisation of the break in same-id pairs then reads as one event); "before" says the pairs part first, and the energy break (a cloud statistic) follows; "part way" says the two overlap in a window one checkpoint cannot resolve.

## Not covered

Steps 128–256 and 256–512 at finer grain (not cached: Pythia's checkpoints go 128, 256, 512); other models; whether the energy break's date (a rule on the cloud's E_β at four grid steps) and the parting's are the same event.

## Worth challenging

1. One extra checkpoint cannot date an onset; the break's date (512) is itself a grid date, not a measured instant.
2. F divides by the fall at 512, not by the final fall.
3. The 0.1 and 0.5 bars are placed.

## No `tools.design_preflight` report

None produced; evidence before the freeze: C5 M1ab's K1/K2 on the same code path (reused). The step-256 checkpoint's presence for seeds 0, 1, 4 was checked in the cache listing, not loaded.
