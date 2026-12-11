# Track C — design: C8′ (s3d), the direction of XA's turned step (Blocked 232 (d))

**Opened 2026-12-10 13:20** on the user's "continue from state", taking Blocked 232's recommendation (d);
**recorded "(d) taken, the user to confirm"**; (a), (b), (c) stay in 232. **Written and pushed with its
script `c8ps3d_replay.py` before any update.** Tier 1, description, one order, one replay per arm. Budget:
1 unit (this, with its writing). Exit: the table below filled, or a known answer refuses.

## The question

C8′ (s3v): XA_3 (A0's 256 weights under T288_3's Adam state at 288, 1.58 × peak at 257–272) moves 0.89 of
E's step (E = BKd158_3: the same weights under their own 256 state) but turned by ≈ 50° (cos 0.646 over the
16 updates), and gives 9 % of E's excess. `status-C.md` (s3v) Parked (iii): **does 288's carried momentum
set the turned direction, and does XA's step come back to E's as m decays (β₁ = 0.9)?** Only 256, 272 and
280+ were saved, so the per-update steps need a replay.

## Runs (≈ 30 GPU-min, beside S4′ U2's queue on the 3080)

Launcher (fixed after `/challenge-pr` round 2 on #479, finding 1): it waits for both S4′ queue scripts, the
reader's included, so it cannot start in the reader's up-to-120 s gap before the last run's cells.

GPU sharing (revised 14:15, before any update: S4′'s Tu4 reader cells take ≈ 60 of a run's 90 min and
≈ 4 GB, so no window inside a run was long enough): launched when no S4′ reader cells run, with S4′'s
trainer paused (SIGSTOP) for the replay and resumed on the launcher's exit (a trap), so no run boundary
falls inside it; the queue is delayed by the replay's length. Refuses below 3.5 GB free and caps itself
at 0.36 of the device (first placed at 4.5 and 0.5; at 14:25 it refused, before any update, with 3.8 GB
free beside the paused trainer's 4.2; the trainer's pool is fixed while paused, so an out-of-memory
error can only land in the replay). **At 14:27 it ran out of memory at the first update under that cap**
(2.79 GB allocated, 0.79 GB more asked, in the cross-entropy over 2 rows × 2048 × 50304), before any update
completed. **So the replays run with n_micro 1024** (one row a micro-batch; the recipe's 512 halves): the
mean gradient is the same, as each micro-batch is an equal share of the batch, and only the float
rounding differs. K2 measures exactly that against the stored runs (made at 512), at 10× one re-run's
gap. If K2 refuses, the replays wait for S4′'s queue to end and run again at 512.
**At 14:30 n_micro 1024 also ran out of memory at the first update** (0.39 GB more asked in the backward,
0.55 GB held in fragments), again before any update completed. **So the replays wait for S4′ U2's queue
to end** (training and reader cells; ≈ 05:00 2026-12-11) and run alone at the recipe's n_micro 512, with
the cap at 0.9: the launcher `Mets_hdd_storage/c8p/s3d_run.sh` waits for it, detached, and pauses nothing.
The three refusals' logs are `s3d_logs/run_refused_1425.log`, `run_oom_1427.log`, `run_oom_1430.log`. Both replays run in one process in turn; Δw is
kept on the CPU (16 × 2 × 280 MB).

| replay | start | rate | updates | saves |
|---|---|---|---|---|
| RE | E's: A0's 256, B_K's 256 Adam state (`c8ps3v_train._start_state("T288_3")`) | 1.58 × peak | 257–272 | each update's Δw (float32, flat, all parameters) |
| RX | XA_3's: A0's 256, T288_3's 288 state (`_start_state("XA_3")`, the swap bit-checked) | 1.58 × peak | 257–272 | the same |

Same data order (seed 2), `n_micro` and `compile` as BK_3's recipe (`check_recipe`), through
`c4_train.step_once`. Nothing else changes; nothing trains past 272.

## Statistics (per update u = 257 … 272; all parameters flattened, float32 → float64 sums)

| name | definition |
|---|---|
| c_XE(u) | cos(ΔX_u, ΔE_u), the two replays' u-th steps |
| c_Xm(u) | cos(ΔX_u, d₂₈₈), with d₂₈₈ = −m̂ / (√v̂ + ε), T288_3's 288 state bias-corrected at its step (β 0.9, 0.95; weight decay left out): the step the carried state alone would take (`adam_direction`, tested against torch's Adam on a zero gradient) |
| c_Em(u) | cos(ΔE_u, d₂₈₈), E's step against the same direction (the baseline: how far 288's momentum lies along E's own path anyway) |
| r(u) | ‖ΔX_u‖ / ‖ΔE_u‖ |
| C(u) | cos(Σ_{≤u} ΔX, Σ_{≤u} ΔE), cumulative; C(272) is (s3v)'s 0.646 if the replays are the runs |
| beside | c_XE(u) on the MLP and on the attention parameters separately |

## Beside, from stored files before the replay (declared 14:40, computed after; CPU, description)

Over the whole window 256 → 272, from the stored checkpoints and T288_3's `state288.pt`, all parameters:
B1 = cos(w₂₇₂(XA_3) − w₂₅₆, d₂₈₈); B2 = cos(w₂₇₂(E) − w₂₅₆, d₂₈₈); B3 = cos(w₂₇₂(XA_3) − w₂₅₆, w₂₈₈(T288_3) − w₂₅₆),
XA's step against the path that made its Adam state; B4 = the same for E. A whole-window cosine mixes all
16 updates, so it can neither date a recovery nor stand in for the per-update reading.

## Known answers (each refuses)

- **K1:** each replay's loss at 257 equals its run's stored `train_log.jsonl` loss at 257 to 1e-6 relative
  (the same start state and batch).
- **K2:** each replay's weights at 272 against its run's stored `ckpt/step272`: ‖w_replay − w_stored‖ /
  ‖w_stored − w_256‖ ≤ 0.01. Calibrated before the run (13:20, read-only): E's stored same-recipe re-run
  (`c8p/s1d/BKd158_3`, (s1d)) sits 0.00091 from E at 272 on this statistic (cos of the two 256 → 272
  steps 0.9999996), so 0.01 is 10× one re-run's gap (first placed at 0.05, tightened on this number).
  On the same files C(272) of the stored XA_3 is 0.6463 against E and 0.6463 against the re-run.
- **K3:** C(272) within 0.03 of 0.646 (the stored runs' value, `status-C.md` (s3v) "Beside").

## Reading (fixed here, description)

- **"Momentum-led"** iff c_Xm(257) > c_XE(257) and c_Xm(257) > c_Em(257): XA's first step points more along
  288's carried direction than along E's step, and more than E's own step does.
- **"Recovering"** iff the mean of c_XE over 269–272 exceeds the mean over 257–260 by more than 0.1 (placed,
  not calibrated: no per-update re-run noise exists for it; K2's re-run gap bounds only the endpoint).
- **Caveat, written before the run:** at 257 Adam's numerator is 0.9 · m₂₈₈ + 0.1 · g, so c_Xm(257) is
  high nearly by construction (unless g's term dominates after bias correction); "momentum-led" is close
  to guaranteed, and the informative half is c_XE's course over 257–272 and c_Xm's course. The carried
  momentum's coefficient decays at 0.9 per update, but c_Xm is a normalised cosine and need not follow
  0.9ᵘ (with zero later gradients the coefficient decays and the cosine stays 1); its course is described,
  not compared with 0.9ᵘ (CodeRabbit on #479 round 2).
- The label is one of "momentum-led, recovering", "momentum-led, not recovering", "not momentum-led"
  (then c_XE's course is described).

**Not established by design:** that the momentum *causes* the low excess (the replays read directions only;
the excess is (s3v)'s); m against v (232 (b)); any other order. One replay per arm, so nondeterminism is
K2's size only.
