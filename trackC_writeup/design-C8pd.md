# C8′ (d) — F⅒ continued past 1000 (design, FROZEN 2026-12-21 by Claude, delegated)

**Frozen by Claude under the user's 12-20 20:35 delegation** ("Claude may freeze a design at its own recommendation
and run it"; listed in `docs/state_log.md` "Delegated freezes"). Tier 1, description against frozen labels; nothing
registered. The item is X13's first (`docs/EXTENDED_STATE.md` X13; ROADMAP §8 C8′ (d); C8's Parked 9). Frozen
before any update past 1000 and before any record past 1000. **K1 passed and K3 passed exactly** at launch (12-21; the
run is detached, `mets_ckpt/c8pd/train.log`).

## The question

F⅒ (C4′ (d)+(f), `c4pdf_train` arm `Ft`) trained seed 0's init flat at a tenth of the peak (1e-4) for 1000 updates. It
left three things cut off at its horizon:

1. **Its transient.** Rule T found one at (752, 784] on every gated τ arm, and it ran to the last state (1000). Its
   end, and so what it is, is unknown (C8 "Not established": "What F⅒'s transient is").
2. **Its induction head.** d2 read "not step": the top head is at 0.057 at 1000, against the bar b = 0.482. F's
   induction date (256, 320] puts F⅒'s dose band at [2048, 4000], past the old horizon.
3. **Its OV turn** (C10 U1): s* is 1000, "end of window", and d is 0.019, unreadable.

The ROADMAP row says "1000 → 2000 (≈ 7.7 h)". **This design goes to 4000.** The registered d2 bands put a dose-clock
induction at 2048–4000, so a 2000 horizon could only re-read "not step", or "neither" for a date before 2048. 4000 is
also the end of the rows C4 verified as contiguous (`c4_train` H2: 4000 × 1024 rows). 2000 is read as an interim
description.

## The arm

**Ft4**: resumes F⅒'s own `resume.pt` at 1000 (model and AdamW state), read-only, never written. It trains 1001 → 4000
flat at 0.1 × 1e-3 on C4's batches (`c4_train.batch_of(rows, i)`, iteration i at update i + 1), with C4's recipe
called unchanged (`c4_train.step_once`, `save_ckpt`, n_micro 512, compile, sdpa, bf16 autocast over float32 master).
Trainer `trackC_writeup/c8pd_train.py`, committed before its first update. Its directory is
`/run/media/system/WDS_500/mets_ckpt/c8pd/Ft4`: HDD_1TB is 98 % full and Mets_hdd_storage is at 82 %.

**Grid E** (placed): every 32 updates from 1032 to 1992 and 2000 (as F⅒'s grid D from 688, which ends 976, 1000); every
64 from 2064 to 3984 and 4000, **and 2048**. That is 65 states, ≈ 18 GB. **Amended 2026-12-21, before any state past
1000 was saved or read** (`/challenge-pr` on #493, round 3, finding 1): 2048 is the dose band's lower edge, and without it a
date first seen at 2064 would read "neither" for an event that may lie inside the band. The trainer was stopped at ≈ 1028
and restarted from F⅒'s 1000 under the amended code; the first launch is kept aside (`Ft4.aborted-grid`). The divergence detector (`c4_train.diverged`) runs over F⅒'s logged losses 1–1000 followed by the
continuation's, and the window is kept in the resume state (`core/train_guard.py`'s note). A refusal is marked and
stays refused.

## Known answers (each refuses)

- **K1 the resume:** `resume.pt`'s step is 1000. Its weights equal F⅒'s saved state at 1000 bit for bit. Its code
  dict equals F⅒'s `meta.json` code.
- **K2 the batches:** update 1001 reads C4's batch 1000. The row hashes of batches 1000, 1001 and 3999 are recorded.
- **K3 the instruments:** C4's records (`c4_read._records_of`) and induction scores (`c4pdf_read.heads`' sequences,
  seed and scorer), recomputed on F⅒'s state at 1000, reproduce U3c's records and `heads_Ft.json["1000"]`: the
  per-transition majority matrices are equal, and the head scores agree within 1e-5. C10's E2 recomputed at 1000
  equals C10 U1's record within 1e-12.
- **K4 the guard:** a reader reads only states covered by `done.json` (`check_readable`).

## Readings (fixed now; the rules are C4′ (d)+(f)'s, `c4pdf_rules` `284f0d10f5ba`, unchanged)

The series is F⅒'s grid D (0–1000, U3c's records and heads) followed by grid E (this arm). The τ arms are the gate's
three (`9.61e-05`, `0.0001`, `0.0003`).

- **R1, the transient's extent** (per τ arm, rule T's `runs` and `transient` on the joined series): **"ends at
  (prev, end]"** if the first qualifying run's last state is before 4000's, else **"runs to 4000"**. Further
  qualifying runs are listed. The joint reading is the label when all three τ arms agree, else "mixed".
- **R2, induction** (`bar_date` with the gate's b, then `label_induction` at r = 0.1 with horizon 4000): "step",
  "dose", "neither" (a date outside both bands, e.g. 1000–2048), or, if no date, the rule's own "not step" (at 4000
  the dose band's end is not passed, so "slower than the dose" cannot be read). **Beside, in that case** (finding 2):
  "no crossing by 4000, the dose band's end", with the top head's value at 4000 against b. Beside: the top head's (layer, head)
  and its series. This is post hoc to P-SCH8, which was scored at 1000. It does not rescore that entry.
- **R3, the OV turn** (C10 U1's `read_run` on the joined E2 series, 0–4000): d, s*, readable. Description.
- **Interim at 2000** (description, not a reading): R1–R3 computed on the series cut at 2000, labelled "interim".
  `done.json` covers a state only after the run finishes, so the interim is computed then, not at 2000 (finding 5).

Beside (no label): the loss and pre-clip gradient norm over 1000–4000; each τ arm's per-state count of transitions
outside {T1, T2}.

## Lean (placed before any update past 1000)

| | P |
|---|---|
| R1: the transient ends before 2000 | 0.50; ends in 2000–4000: 0.25; runs to 4000: 0.25 |
| R2: "dose" (a date in [2048, 4000]) | 0.45; "neither" (before 2048): 0.20; no date by 4000: 0.35 |
| R3: s* after 1000 | 0.65 |

## Cost, exit and budget

**≈ 22 GPU-h of training** (≈ 27 s an update, measured at launch), then ≈ 1 h of records, heads and E2. The
frozen text said ≈ 12 h, from F⅒'s log's `wall_s` 14319 at 1000, but that counts only its segment resumed at 480 (520
updates, 27.5 s each). Corrected at launch, before any state past 1000; the ROADMAP row's ≈ 7.7 h per 1000 was right.
**Exit:** R1–R3 read at 4000, with K1–K4 passing, one table on `status-C.md`. **Budget: 1 unit + close-out.** If the
run refuses (divergence, a failed K), the unit closes on the refusal.

## No `tools.design_preflight` report

Each reading reuses a rule that has already been calibrated. Rule T's gate G-T was planted on F and A0 at C4′ (d)+(f)
U1. The bar rule's gate G-I passed there. G-d2 planted stretched induction series at ½ and ⅒ and returned "dose" and
"not step". C10's statistic had its own leans and nulls. Nothing new is placed but grid E and the horizon. Grid E's
spacing matches grid D's from 688 to 2000, and is twice that after 2000.

## Not established, by design

One run, one seed, one order. F⅒'s clock at 4000 is F's at 400 by dose, so this covers only F's early life. It cannot
say "slower than the dose" (that needs a horizon past 4000 and rows C4 did not verify). It does not test what the
transient does to the model (C8′ (f)).
