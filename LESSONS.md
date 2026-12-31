# LESSONS — what we got wrong, and what we do differently now

Written for a human to read top to bottom. Each lesson is a **pattern** that
cost us more than once, with the concrete instances, what it cost, and the rule
it produced. The last column in each says **where the rule lives** — a rule that
lives only in prose gets forgotten, which is lesson 1.

Add to this file when something goes wrong (Claude does this as part of the
stop protocol in `CLAUDE.md`). Newest instances go at the top of their lesson.
If a new mistake fits no pattern, start a new numbered lesson.

**Status key:** ✅ enforced by a tool (lint/test/hook) · 📋 written in `CLAUDE.md` ·
⚠️ known, not yet enforced.

## What keeps recurring, and what stops it

Rule (2026-12-23, the user's): **a third instance of one mistake gets code (a check, a tool, a test), not another
sentence.** Update this table when an instance is added.

| mistake | lesson | what stops it now | still open |
|---|---|---|---|
| A session starts from an old `STATE.md` | 1 | ✅ hook prints the newest STATE, unmerged branches included (12-23), and flags a forked one (`DIVERGED STATE`, 12-29) | a run stopped or a decision made in chat and not written down |
| Finished work reads as open | 1 | ⚠️ partial: lint `roadmap-row-status` (12-24), `queue-row-answered` (12-27), `queue-open-only`, `page-queue-line` and `memo-cites-decision` (12-29), `carried-pointer` (12-31) | a finished row in other words; a closure with no page; `STATE.md`'s rows |
| A series is described from rows picked to print | 1 | sentence: compute a window claim over all its rows (12-24) | nothing checks it |
| A written time is guessed | 1 | ✅ lint `written-commit-time` | times with no commit hash beside them |
| A run-time estimate is wrong | 1 | 📋 `tools/rate.py` (12-23), `--recent N` for the current load (12-30, after a quieter run's wall time was quoted) | nothing forces it; logs without `wall_s` |
| An empty or degenerate record reads as a result | 2 | ✅ `core/records.write_record`, lint `json-writer` | runners written before them |
| `require=` names a text key | 2 | ✅ lint `require-text-key` | |
| A record is reused after its code or inputs changed | 2, 3 | 📋 `core/record_load.py` (12-23) | ⚠️ no lint forces it; older runners |
| A run dies with the session, or two jobs exhaust the GPU | 2, 3 | 📋 `scripts/launch.sh` (12-23) | jobs started any other way |
| A red CI goes unseen | 5 | 📋 `scripts/status.sh` at session start | |
| An unchecked commit turns CI red | 5 | ✅ `scripts/hooks/pre-push.sh` (12-27), where linked | tiers 1 and 3 are not in it |
| A gate or rule that cannot pass or fail | 6 | ✅ lint `design-preflight` (`tools.design_preflight`) | ⚠️ the largest group; new shapes on 12-18 and 12-19 |
| A control or null frozen without being run on a planted case | 6 | ✅ lint `design-preflight`: a "Tried before the freeze:" line, new designs and new amendments against `tools/freeze_baseline.cfg` (12-28) | it asks for the words; a line can say "nothing"; a freeze written as plain prose in an old design passes |
| A planted null that shares the bar's generator | 6 | ✅ lint `planted-null-fault` (12-24) | it asks for the fault in words; nothing tests the sentence |
| A training constant of the released runs is assumed, not read from their config | 6 | 📋 the early-steps peaks are pinned by a test (12-29) | other simulators and schedules; no comparison with released weights is forced |
| A headline says more than its table | 11 | 📋 `/challenge-pr` | review only |
| A figure is rounded twice, from a printout | 11 | sentence: round once, from the record (12-27) | ⚠️ no check designed |

---

## 1. Handoff documents go stale, and the next session trusts them

- **2026-12-30, X19t past 3072 steps, an estimate taken from a run on a quieter machine.** `STATE.md` gave
  "≈ 13:00" (about 4 h for 9216 steps) from the earlier 3072-step runs' wall time. At 10:38, beside the 160m GPU
  chain and three CPU audits, it ran 18 steps a minute, and STATE was corrected to a projection of ≈ 17:20 (8 h 30
  min). When the n-gram audit ended the rate rose to 24 a minute, and the recorded run took 6 h 03 min (ended
  14:50). No run wasted. Rule: **quote a wall time from two timed observations with completed training updates
  between them, under the load the run shares now** (not the step-0 print, which includes setup; and a rate over the
  whole log averages earlier loads: `tools/rate.py` combines all segments; `--recent N` reads the latest segment's last N
  records). Re-quote when the load changes (a co-running job ends or starts).
- 2026-12-29 (the user's report: "we don't acknowledge that certain things are already completed"). A pass over
  `STATE.md` and `EXTENDED_STATE.md` against the tree found live instances: a causal key-read ablation listed "still
  open" (dropped at X21's close, 12-18); Blocked 9 asking about CLAIM-C's scorer (withdrawn 11-01); a paper wording row
  already met; STATE's "two overstatements found" (both already fixed on the findings page); "220–223, 226: taken"
  under "waiting on the user"; five "Done" notes among the queue's ideas. **Where it comes from:**
  1. A result is written in a status page; the row that offered it lives in another file, and closing forced only the page.
  2. Rows kept their finished parts in place ("(d) done…, (e) done…; open: (g)"), so the open part was buried.
  3. Work closes under another ID (X10 as C10 U2r, X19a‴ by X19a⁗), so no lint could join them.
  4. IDs are reused: the transport plan's X1–X8 are not the queue's closed X1–X8 ("X7 (training)" read as closed X7).
  5. A defect is recorded as found and not updated when fixed.
  6. The two lints (rules 15, 17) each join on one narrow key.

  Now code, **partial**: `queue-open-only` (no struck text or closing words in the queue) and `page-queue-line` (a
  result page dated 12-29 or later names the rows it closes, and they must be gone). `/challenge-pr` on #496 (seventh
  round) ran the first pattern on the old rows: **of the six instances above it catches one** (the "Done" notes); the
  rest are facts, not words. The page line looks only forward, and passed an ID it could not match until it was made
  to refuse it. **Not covered:** a closure with no page or an undated heading, `STATE.md`'s own rows, a row nobody
  names. So the rule stays: **before a row is offered, grep the status files for its subject.**
  2026-12-31, `carried-pointer` (rule 21, the queue's §6 row): a page dated 12-31 or later that carries a Parked item
  to the queue names its row's ID, which must be open, in `STATE.md`, or closed by a page. Forward only, like rule 19.
- 2026-12-29: **the same cut dropped a standing decision** (214 (c), "no paper focus") out of every live file: it sat
  in STATE's "Direction check", removed as history. Now in ROADMAP item 37. Rule: **a section cut from STATE is read
  for decisions still in force, and each gets a live home.** And its "Last updated 12:10" was written at 11:31, a
  guessed time: take it from `date` in the command that writes it (no code: cloud sessions write UTC).

- 2026-12-29: **the hook printed a STATE that was 8 hours behind.** It takes the unmerged branch whose last STATE.md
  commit is newest. A cloud session forked from #496 at 09:05 and added one line to STATE in the evening; #496 rewrote
  STATE at 14:58 and was passed over. Both forks also held commits the other lacked. Now code: the hook prints
  `DIVERGED STATE` for an unmerged STATE change newer than main's that the printed one lacks
  (`tests/test_session_state_hook.py`; one older than main's last STATE commit stays silent).
- 2026-12-29 (the older-decisions memo, CodeRabbit on #497): **the memo recommended dropping `P-ST1`, which you had
  dropped on 12-10.** I wrote it from the status files' option text and did not look in `docs/state_log.md`'s decision
  tables. Now code: lint `memo-cites-decision` (rule 20) makes a memo section or a queue §5 line about an item in
  such a table cite the decision's date.
- 2026-12-29: **STATE said the 160m chain was running and to keep it running, after you had stopped it.** The stop
  (12-28 ≈ 21:40) went into a memory note and not into STATE or a commit. A process check at session start caught it
  before anything was restarted. Rule: **stopping a run is a unit: STATE says so in the same turn.**
- 2026-12-27: **two options offered to the user were already done, and both were picked.** "Training-symmetry
  leftovers: Q11 and the rank half of Q9" (the rank half is §16.2, 12-24) and "C10 residuals" (closed 12-20 as
  C10 U2r; its EXTENDED_STATE row still read open). The rule of 12-24 ("grep the status file's headings before an
  option is offered") was prose and was not followed. Found before either was run. Now code: lint
  `queue-row-answered` (rule 17) refuses a queue row naming a Blocked number that has a closed or dated status
  heading, and a "Still open" clause naming a `Qn` that has a dated section in its MATH file. A `Qn` outside a
  "Still open" clause is not checked, nor is an ID-less wording ("how far the span reaches").
- 2026-12-24: **STATE and a pushed commit message said the 160m arms were launched when they were not.** One command
  wrote `resume.sh`, then checked, committed and pushed the text saying "launched"; nothing ran the script. Found about
  five minutes later, on the next step, so nothing was lost. Rule: **write "running" only after the run's first output
  has been read** (the same order "open the first output" already asks for).
- 2026-12-24, twice in one day (and C9 that morning): **options put to the user from queue lines, not from the status
  files.** A batch question offered "how far the span reaches" (read by X19a⁗ on 12-19, under a different ID) and "IOI
  floor vs OV turn" (X19h, X19h′, 12-19), and the user picked both. Rule: **before an option is offered, grep the status
  file's "on one page" headings for its subject, not for its row ID.** Third instance today; no code yet: a queue line
  and the page that answers it share no key a lint could join on.
**What happens.** A handoff says "X is open / green / doesn't exist", the
world moves, nobody updates the line, and the next session acts on it.

**Instances.**
- 2026-12-24 (X13 (f)'s neuron page, `/challenge-pr` on #494, finding 1): **a share was worded as a change in its
  numerator's rival.** R²_uni rose 0.60 → 0.92 and I wrote that the context had left the stream. Both parts of the
  variance had collapsed, 45× in total, under a shared vector that LayerNorm divides by. No producer recorded the
  variances the share was of. Rule: **a ratio is reported with its denominator, and a word about one of its parts is
  checked against that part's own number.**
- 2026-12-24 (X13 (f)'s previous-token page, `/challenge-pr` on #494, finding 2): **a series described from the rows
  I had picked to print.** I wrote that B_P's block-5 head "rises to 0.46 at 272 … below the bar" from a printout
  filtered to a list of steps that left 268 out, where it reads 0.52, above the bar and inside the window. The record
  was right and the rule's word unaffected; the sentence to the user was false. Same shape as the next instance (a
  whole read from a part). Rule: **a claim about a window or a series is computed over all of its rows (a max, a
  min), never read off selected ones.**
- 2026-12-24 (the spare-time question to the user): I offered "C9: write its design, it never started" after reading
  the first 700 characters of its ROADMAP §8 row, which open with the old "left: U0, U1, U2, U3"; the row closes 2.6 KB
  later with "closed 2026-11-26". The user picked it on that false premise (with X13 (f), half of it done by C8′ (s1)).
  Found on opening the work, before anything was written or run. Third time from that table (X7 and X8, stale rows
  copied from C8′'s first cell, 12-13), so it got code: each §8 row's second cell opens with `**Status: …**` (lint
  rule 15). Rule: **before offering or opening a unit, read its row to the end and its status file, not its head.**
- 2026-12-21 (C8′ (d)'s design): I wrote "≈ 12 GPU-h" from F⅒'s log's `wall_s` 14319 at step 1000 and over-rode the
  ROADMAP row's ≈ 7.7 h per 1000. `wall_s` restarts at a resume, and F⅒ had resumed at 480, so 14319 s was 520 updates
  (27.5 s each). The row was right; the run takes ≈ 22 h. The same session launched it with the tool's background
  runner, which ends with the session; it was stopped before its first `resume.pt` and relaunched with `setsid nohup`.
  Rules: **a rate read off a log divides by the updates since that segment's start** (its `segment` line); **a run
  longer than the session is launched detached from its first update.**
- 2026-12-21 (working the user's 12-20 20:35 queue): the queue offered "**X1e Parked** (what in m sets the amount;
  reopens C8′)", copied from EXTENDED_STATE's X1e row. That row's Parked text had been carried to X1f at 16:15 and
  answered by C8′ (s3x) Stage 1 at 16:46 ("none orders"; the line closes), and 257 (a), in the same 20:35 batch, kept
  the line closed with no held-out rebuilds. The X1e row never pointed to X1f, so the user picked a done item. Nothing
  was run: any new candidate on the six stored states could only be tested on rebuilds that 257 (a) rules out. Rule:
  **when a Parked item is carried to another row, the source row says "carried to Xn" in the same commit; an option
  put to the user is checked against the rows it was carried to.**
- 2026-12-15 (asking the user which Blocked items to take): I quoted 232 (b) as "two arms, about 1.5 GPU-h,
  needs no new design freeze", copied from STATE's and EXTENDED_STATE's X6 row. Written out, it needed a new
  design (no (s3v) text fixes which moment goes where) and two flat controls ((s3v)'s own rule), so 2.9 GPU-h.
  The user ticked it on the quoted terms; the design states the change. Rule: **a cost or scope put to the user
  for a decision is checked against the design it would run under, not the queue row's estimate.**
- 2026-12-13 (opening the next unit from `docs/EXTENDED_STATE.md`): rows X7 (C8′ (b), the collapse's depth) and X8 (C8′ (a), the late-overshoot control) were queued as open, "≈ 10 GPU-min" and "≈ 1 GPU-h"; both closed on 2026-11-30 (`status-C.md` "C8′ unit 2, (b)": P-SCH11 does not hold; "C8′ (a)+(b) on one page": R_late "early"). The queue copied the lettered list in ROADMAP §8 C8′'s first cell, which still says "none scheduled", and nobody grepped `status-C.md`. Found before any run (the check `CLAUDE.md` Start 3 asks for: grep the status file for the item's name); rows now say done. Rule: **a queue row quotes its item's last status line, not the roadmap's first cell; before opening a unit, grep `status-*.md` for its name.**
- 2026-12-04 (drafting P-I5 on `L0H3`, Blocked 2): `status-8.md` and `PROJECT.md` §3.26 gave
  `L0H3`'s ΔNLL as −0.839, "ablating it improves the readout", with no mode; it is the
  zero-ish catalogue, and under `mean` (the mode §3.15 requires at 70m, and P-I5's) it is
  +2.744. The same docs called `L0H3` "the matcher", and Blocked 2 offered "a new
  registration on `L0H3`" from that word: nobody had compared it with P-I5's text ("an
  induction head") or its pair set (`ids[key−1] == ids[query−1]`, not `L0H3`'s same-token
  pattern). The user decided on the option as written. Rule: **an ablation number names its
  mode; an option that retargets a registered test quotes the test's statement and pair set
  beside the new target.**
- 2026-12-03 (the user's Q&A, Blocked 13): STATE had said since 2026-10-04 that 2412.09080 was
  "still needed", and I asked the user for it; the PDF and the LaTeX source had been in the main
  tree's `docs/readings/` all along. Sessions work in `../Mets-work`, and a worktree holds no
  untracked file (PDFs, arXiv sources, `data/`), so any check run there says "missing". Rule:
  **an "absent" claim about an untracked file is checked in the main tree**
  (`/run/media/system/WDS_500/Mets`), never in the worktree.
- 2026-11-27 (the literature ledger): `docs/LITERATURE.md` §1, the one map of the scan files,
  lacked 25 of 44: 20 track and thread scans (added in C8 U0, `cc7f14d`) and, found only when a
  script read the tree, `lit-1d.md`, `lit-1e.md`, `literature-8.md` and the two
  `archive/docs/` scans. Two §2 rows were joined on one line, so one paper read as another's
  [R]. Nothing compared the index with the tree; each scan's session added its file and not
  always its row. Rule: **a new scan file gets its §1 row in its commit** (lint
  `lit-index-row`, `CLAUDE.md` "Literature scans"); the paper → file view is generated
  (`tools/lit_ledger.py` → `docs/lit_ledger.md`), not kept by hand.
- 2026-11-22 (C4′ (c)'s close-out): the same lapse again, five days after the rule below was
  written. `lit-C4pc.md` Parked 1 (Kosson et al.) said "read before U3's reading"; U3 read and
  scored without it and noted it as "goes to the close-out" only after the scores. It changed
  no cell, since the item said it could change wording only. The rule was written as a rule,
  but no step of U3's start ran it. Rule (made operational): **a Parked item addressed to a
  unit is quoted in that unit's first commit message, with its disposition.**
- 2026-11-17 (C4′ (c)'s design): ROADMAP C4′ and Blocked 165 costed (c) as "on the unused
  3.2M rows of shard 0", with A0′ "to 4000, about 40 GPU-hours", and said R3 might be settled by
  a pair stopped at 1000. The user chose (a) on that text. The rows reach 3149 updates, not 4000
  (one division), and C4's date rule needs both arms to 4000 (its plateau and gate), so the 16
  GPU-hour pair reads none of C4's dates. The design caught both before anything ran. Rule:
  **a cost or feasibility line in a Blocked option is checked against the data and the rule it
  relies on before the option is offered** (the same rule as the 164 instance below, for costs).
- 2026-12-07 (C8′ (s2′)'s design): §10 45 and Blocked 226 (e) costed (s2′) as "a run on another
  order or factor, with a re-run for its spread (≈ 1.5 GPU-h)". Every stored arm's `train_log.jsonl`
  already held the statistic named (pre-clip ‖g‖, `step_once`'s `grad_norm`): 15 arms on three
  orders and 8 re-run pairs, read on the CPU in seconds. Caught when the design listed the stored
  runs; nothing ran. The same rule: **before costing a run, list what the stored logs already hold.**
- 2026-11-17 (C4′'s close-out): `lit-C4p.md` Parked 1 said "read before U2's code is written"
  (2509.26643's full text, as a seed scale for (b)). U2 wrote its code and ran without reading
  it, and nothing said so. U2's own seed pass made the reading moot, so nothing was lost, but the
  deadline passed silently. A Parked item with a deadline ("before unit N") is a precondition of
  unit N. Rule: **at a unit's start, list the Parked items addressed to it and close each (done,
  dropped with why, or moved)**.
- 2026-11-17 (C4′'s close-out): U2's sentence "F's r (0.33–0.67 from 8 to 256) exceeds every
  seed's distance from the released run (≤ 0.40)" was copied into the card and STATE. The
  comparison holds step by step (at 128, 0.33 against 0.19), but the two ranges printed side by
  side overlap. `/challenge-pr` on #359 did not catch it; the close-out's claim check, keyed on
  the records, refused the range-against-range version. Rule: **a comparison quoted with two
  ranges says whether it holds per step or between the ranges; key it before it is copied.**
  Same close-out, `/challenge-pr` on #360 (finding 1): Blocked 164 told the user the early window
  was "3–5 δ" (it is 1.25–4.64 δ, with the two nearest approaches inside it), and the user chose
  the option that put "early by a wide margin" into `paper/`; "wide" was true only against the
  same-init null and named no reference. Rule: **a margin word ("wide", "firm") names its
  reference, and a number in a Blocked option is read from the record, not from the unit's prose.**
- 2026-11-22 (C4′ (c) U2, #363): `status-C.md`'s re-run line ("`bash u2_chain.sh`; the exit
  in `u2.exit`") was written at launch and never revisited. Each of the four resumes rewrote the
  script to hold only its own segment, so at the end a fresh run would have trained A0′ to 4000
  and skipped F′ and H4′ at 1000, and `u2.exit` never existed. Separately, the resume row quoted
  F′'s re-training gap from steps 614–620 (≈ 1e-5); the full window reaches 2.4e-4 at 636.
  STATE's Blocked 167 also stayed open after it was decided. All three caught by `/challenge-pr`
  on #363, which listed the folder and recomputed the gaps from `train_log.jsonl`. Rule: **a
  script edited in place on each resume is a log, not a re-run recipe. The recipe is written
  out as the whole command sequence, and a gap is quoted over the whole window.**
- 2026-11-15 (training-symmetry register, #353): the register quoted block J's "0.5005 at step
  512" from `FUTURE_IDEAS.md` §2 B; the record (`qk_symmetry_sweep.json`) has 0.500542 at step 0
  and 0.500665 at 512, and its "2 % of the way to identity" was 4.5 %. The same PR proposed a
  positive control ("the non-rotary key bias stays bit-identical") without opening the local
  checkpoints, where it is 458 by 143000 (layer 23). Both caught by `/challenge-pr` on #353,
  which read the JSON and the weights. Rule: a number quoted into a new doc is read from its
  record, not from a summary of it; a prediction about local data is checked on that data
  before it is written as a control.
- 2026-11-08 (T5′ U1): STATE's Blocked 142, `status-T.md` "T5′ U1 resumed" and `design-T5p.md`
  listed `t5j.outcome_row`'s refused-run flag as left in U1; it had landed with U1's first commit
  (`02ecc4e`, with its test). Caught by grepping before writing it; no work repeated. Same rule:
  check the tree before acting on a "not done".
- 2026-10-29 (Track T, T1): #282 flagged a mismatch on Dodecahedron's card (40B tokens against
  9536 × 524k = 5.0B), and still built T2's token range (~1024–2048) on 524k; `/challenge-pr` on
  #282 then made "the three ranges do not overlap" a reason for T2 and merged it. The card's
  524k is per GPU ("64 micro × 4 accum × 2048", 8 × H100): 8 × 524k × 9536 = 40.0B. T1's first
  fix then claimed "four disjoint ranges, no decision waits" from seed 0's bracket alone;
  `/challenge-pr` on #283 re-derived on A5's nine-seed (128, 512], where the tokens window
  overlaps both others (`trackT_timaeus/status-T.md` "T1, the inventory", Q3). No run was spent.
  Rule: a number a document has itself marked as conflicting is not used to justify a unit until
  the conflict is resolved or both readings are carried, and a mapped window starts from the
  registered spread, not one seed.
- 2026-10-22 (C2 unit 4): a range typed by hand after `/challenge-pr` on #256, "the centred count
  at the break is 0.17–0.50 of its own plateau", went into `status-C.md` (twice), `PROJECT.md`
  §3.67 and the STATE line, and was reviewed and merged. Computing it from the record for the
  draft gave 0.07–0.50: seed 4's B-matched arm (2 of 28) had been left out. No reading moved
  ("below half on every seed but the tie" holds). Caught only because the draft renders every
  number from its record; a post-hoc number typed into a status table had no such check.
  **Recurred 2026-11-26 (C9 U3 → close-out):** U3's "Not established" paragraph, written after
  `/challenge-pr` on #384, said the arms dated 512 sit at "0.48–0.58" of plateau, and STATE
  repeated it. Keying it for `paper/` (`c9u3.at512_read512`) gave 0.50–0.58: 0.48 is an arm
  dated 1000. The unit's own table, generated beside it, was right. Again caught only by the
  render step; a prose range written from a table by eye is the same unchecked number.
- 2026-10-22 (C2 unit 3c): `lit-C2-unit1.md` §5 recorded GPT-2 small's warmup as "4000 steps,
  linear" from the trainer config ([R]), and §5's prediction table was built on it. The logged LR
  in every seed's `trainer_state.json` is logarithmic (DeepSpeed's default warmup type; half the
  peak by step 100). The config names the warmup's length, not its shape. Caught before the
  freeze, because the design re-derived the predictions from the log; it moved the dose's E₁
  band from (303, 605] to (29, 119]. In the same session the start hook printed the main tree's
  `STATE.md` (2026-10-20) while `origin/main` was at #257 (2026-10-22). Rule: **a schedule an
  analysis maps through is read from the run's own log, not its config**.
- 2026-10-22 (C2 unit 3s): unit 3's Parked 2 and Blocked 96 (b) costed the seeds unit as "a
  re-download of about 160 checkpoints (the seed checkpoints are no longer in the HF cache)".
  All 162 (9 seeds × 18 steps) are in `HDD_1TB/mets_data/hf`, where A5 put them and where
  `STATE.md`'s disk line says they are. "No longer in the HF cache" was true only of the default
  cache. The user chose (b) on that cost; it was a cheaper option than written, so the choice
  stands. In the same session the start hook printed the main tree's `STATE.md` at #240 while
  `origin/main` was at #255, the third time. Rule: **a claim that an input is absent names the
  place it looked, and an option's cost is checked against `STATE.md`'s disk line first**.
- 2026-10-19 (A3 opened): Claude put "A3 first, and start the 9-seed download now" to the user as
  the recommended answer to #231's finding 4, from the reviewer's wording alone; the user took
  it. The decided `design-A5.md` (step 3, and its line 19) registers *before* the seeds are
  downloaded, which is what makes A5 a held-out test. Caught one call later by reading the
  design before launching; the download half was dropped and said so, with a second reason
  that was wrong too ("131 GB would not fit, 50 GB free": that is WDS_500; A5's target
  `HDD_1TB` had 265 GB, as `design-A5.md` itself says; `/challenge-pr` on #232, finding 6). Again, the start hook printed `STATE.md` at #211 with `origin/main` at #231.
  Rule: an option offered to the user is checked against the decided text it touches first.
- 2026-10-19 (B3 unit 2): again, the start hook printed the main tree's `STATE.md` at #211 while
  `origin/main` was at #225 (14 PRs on): the main tree is never pulled, and the hook reads it.
  Caught by Start step 1's check; read `STATE.md` from the fresh branch instead. Fix not made
  (the hook could print `git show origin/main:STATE.md`); parked here as the cheapest one.
  2026-10-23 (C5 unit 0): again, at #239 with `origin/main` at #262 (124 commits behind).
  2026-10-25 (B7 unit 0): again, at #240 with `origin/main` at #270 (170 commits behind); the
  hook's output was 50 KB, so even the stale copy was read from a file, not from context.
  2026-10-25 (B7 unit 1b): again, at #240 with `origin/main` at #272.
  2026-11-06 (T5 beside stage): again, at #300 (dated 2026-11-01) with `origin/main` at #312;
  Blocked 134 was read from `git show origin/main:STATE.md`. The same session's prompt carried
  "decided (a/b/c)" unfilled, a template, not a decision; asked, not inferred.
  2026-11-06 (T5 U5): again, at #300 with `origin/main` at #313. #307's fix (the hook prints
  `origin/main`'s copy) is merged, but the hook runs from the main tree, still at #300, so the fix
  never ran: a fix to the startup hook reaches a session only once the main tree is pulled.
  2026-11-07 (T5′ pause): again, the hook printed `STATE.md` at #300 (2026-11-01) with
  `origin/main` at #318 (2026-11-07); Blocked 139 was read from `git show origin/main:STATE.md`.
  2026-11-07 (prompt library U0): again, #300 against #319, five sessions after #307's fix
  merged. The main tree (clean but for untracked `data/`) was fast-forwarded this time, so the
  fix runs from the next session. Rule: a session that finds the main tree behind and clean
  fast-forwards it (`git merge --ff-only origin/main`) before work; "another session may use it"
  is a reason to check it is clean, not to leave it stale.
- 2026-10-10 (roadmap session): in conversation Claude proposed registering a confirmatory test
  on 410m's held-out prompts. The rung policy (`p8_scale_ladder/design-8.md`, quoted on the 7d
  and 7e cards) keeps 410m exploration-only, while `status-10.md`'s card holds 12 prompts out on
  410m as a confirmation set (undecided, `docs/PHASE_REVIEW.md` "Open" 1–4): the docs are in
  tension, and the proposal followed neither. Caught by reading the cards before writing the
  plan; the roadmap's first draft then pinned the tension on `handoff-10.md`, which agrees with
  the policy (`/challenge-pr` on #185, finding 3; `docs/ROADMAP.md` §10.3). Rule: before
  proposing a registration, read the rung policy, the phase card and its standing constraints.
- 2026-10-10 (Stage 3 closed): `STATE.md` Blocked 36 (d) offered "take Stage 2 or Stage 4"
  from `handoff-10.md` alone, while the open roadmap #185 (same day) moves Stage 4 to Track A
  and never mentions Stage 2. The user picked (d) on that text. Caught at the next unit's
  start, by reading #185 before choosing. Rule: an option in Blocked names any open PR
  that re-homes or drops it. Also, again: the start hook's `STATE.md` was 15 commits old.
- 2026-10-10 (OV1s): #182 merged with `STATE.md` "Open PRs" still calling
  itself open and listing worktrees and branches that were already gone. The
  correct line was in `../Mets-work` as an **uncommitted** edit made after the
  PR's last commit (12:30, merge 12:34), so the merge never got it, and the
  worktree could not be removed without losing it. Also, again: the printed
  `STATE.md` was the main tree's, one merge behind. Rule: a Stop-protocol
  doc edit made after the push is pushed before the merge, or the PR is
  not ready; `git status` in the task worktree is part of "done".
- 2026-09-25 (Stage 1 step 3): `handoff-10.md` §1.1's table, the number that
  launched Stage 1, said "mean over 8 prompts". It was 9: the pilot has
  `short_heterogeneous`, which Stage 0 does not. Nothing broke, because §1.6
  re-derived from source; found only when a 9-prompt pilot run reproduced
  every value. Also: this session's printed `STATE.md` was the main tree's,
  12 merges behind `origin/main` (the fast-forward is refused to Claude), and
  the handoff header still said "launch chunk 3" a day after Stage 0
  finished. Rule: Start step 1's "older than `origin/main`" check reads
  `git show origin/main:STATE.md`, not the printed copy; a first-look table
  names its input set (Name the input).
- 2026-09-24 (phase review session 8): `handoff-10.md`, the active thread's
  runbook, still said "relaunch chunk 1" two days and one chunk later, and
  its Stage 0 done-line still counted option A's 228 directories after
  option B (380 runs) was decided in §0.3 of the same file. `STATE.md` had
  been kept current each time; the handoff header had not. Rule: Stop step 3
  covers the handoff's header and done-lines, not only its body.
- 2026-09-23 (phase review session 2): the card staleness lint (#75) watched
  a card's own status file and the phases it **depends on**, and those are
  upstream. Of the 7 corrections on Phase 1's card, 3 came from phases
  Phase 1 **feeds** (`status-1c.md`, `status-10.md`, `math-10.md`) and 1 from
  `PROJECT.md` §3.51. None of them touched `status-1.md`, so the lint could
  not see them. Hashing the sections the pointers name would have caught
  none either: that watches only sections a card already cites, and each
  correction arrived in a section nothing cited yet.
  `/challenge-pr` on #75 flagged the gap, and counting Phase 1's list settled
  it. The rule was designed by argument; the card's own data answered it.
  Fix: a correction to an earlier phase adds one line to that phase's
  `## Corrections received`, so the existing hash sees it.
- 2026-09-23 (same session): `status-1b.md` said "Nothing has been rerun"
  for five weeks while a populated post-revision Pythia run (243 runs,
  2026-08-17) sat in the main tree's `results/p1b_pilot`. The only mention was
  a disk-inventory line in `PROJECT.md`. Found by `find` while filling the
  card's Inputs field. Rule: a card session checks `results/` and `data/` for
  the phase's runs, not just its status file (`docs/PHASE_REVIEW.md` workflow).
- 2026-09-23 (phase review session 3a): the same batch (run 2026-08-14,
  rerun 2026-08-17 over the same dirs) also ran Phase 2b and Phase 2d on
  Pythia, and neither status file said so. `status-2d.md` said `P-T1` /
  `P-M1` were "not run against real artifacts", and the 2026-09-19 audit
  declined to compute their statistics to avoid a peek, while 54 files on
  disk already held those statistics in the LN frame. An audit that reads the
  docs and the registry cannot see a run nobody wrote down; `ls results/` can.
- 2026-09-24 (phase review session 5): the same pattern a fourth time, the
  other way round. `status-7.md` said "still nothing has executed against any
  model" and listed `P-I1` as "not run" for three weeks after all 19
  `data/phase7/` tables were written and `P-I1` scored on them. The runs *were*
  recorded, in `PROJECT.md` §2, §3.6 and the provenance audit; the status file
  was never told. Its header even contradicted its own audit section below it.
  Same fix: the phase's `## Corrections received`, and `ls data/phase<N>/`.
- 2026-09-23 (phase review session 3b): the 2026-09-19 e-value audit listed
  four "blocking decisions nobody has taken". Two had been taken in August:
  `P-T1`'s amendment landed 2026-08-11 with the code (`PREDICTIONS.md`
  addendum, registry statement), and the P6 unit was registered `model`
  2026-08-25 (`r2_r4_null.py`, registry `null_construction`). The audit read
  each entry's stale `notes` field and its own phase prose. The error then
  spread to README, `EVALUABILITY.md`, `INDEX.md`, `docs/PHASE_REVIEW.md` and
  STATE Blocked 5, which asked the user whether "the amendment can still
  land". Found while filling the cards' Registry field against the code. Rule:
  an "X is undecided" claim is checked against the code constant and the
  registry's structured field, not against a notes field.
- 2026-09-24 (phase review session 7): `plan-9.md` (2026-09-20) listed E5,
  `P6-R4`'s unit, as a decision for a human; it had been taken 2026-08-25.
  Its E0 (transport) ran as Phase 10's F1 about ten hours after the plan was
  written, and nobody passed that back, so the plan said "unrun" for four
  days. Same rule, plus: a result that answers another phase's ladder row
  gets a pointer in that row. (`/challenge-pr` on #83 corrected my first
  count here, which also charged the plan with a 5c claim that was right
  when written.)
- 2026-09-23 (phase review session 3a): I wrote that the 243-run Phase 2 sweep on disk
  "is not the Study B" `status-2.md` describes, from three columns that
  differed, into the card, `STATE.md` and this file. `/challenge-pr` on #77
  recomputed the per-step totals and found the same measurements, differing
  only in the decompose columns. Rule: before calling two runs different,
  compare the columns that should agree, not only the ones that differ.
- 2026-09-23 (phase review session 1): the SessionStart hook printed the main
  tree's `STATE.md`, and the main tree was 9 commits behind `origin/main`
  (nobody pulls it after a GitHub merge). It said chunk 1 was killed and
  `claude/archive-followup` was open; both were stale. Start step 1's
  "older than `origin/main`" check caught it. A fix that removes the check:
  have the hook `git fetch` and print `git show origin/main:STATE.md`
  (a `.claude/settings.json` edit, so it is the user's to make).
  **Again 2026-09-24:** 20 commits behind (#84–#90); the hook's `STATE.md`
  said chunk 3 was the user's to launch and listed parked items since done.
  The same Start check caught it; the hook fix is still unmade. **Third time,
  2026-09-24 (after #91):** the main tree sat at `21391c2`, 26 commits behind (#84–#91);
  the hook's `STATE.md` said chunk 2 was running and Stage 1 not started.
  **Fourth, 2026-09-25 (after #98):** the main tree was 3 commits behind, and the hook's
  `STATE.md` still named Phase 10 as the active thread; Start step 1 caught it.
  **Fifth, 2026-10-02 (after #130):** 5 commits behind; the hook's `STATE.md` said unit 0
  was in a PR and unit 1 next, when unit 1 had merged. Caught by Start step 1.
  **Sixth, 2026-10-02 (after #132):** 15 commits behind (#130–#132); the hook's `STATE.md`
  said unit 1 was next. Caught by Start step 1; the session worked from `origin/main`.
  **Again 2026-10-05, three sessions running (after #146, #147, #148):** one merge behind
  each time, so the hook printed the previous unit's in-PR `STATE.md`. Caught by Start step 1
  each time. Every session fast-forwards the main tree at its start, never at its end, so the
  next one always lags by the merge that came after. The hook fix is still the user's.
  **Again 2026-10-06 (after #152):** 5 commits behind (`6abbcb8`, #151's merge); the hook
  printed R6's in-PR `STATE.md`. Caught by Start step 1 (read `git show origin/main:STATE.md`).
  **Again 2026-10-15:** the main tree at #194, 9 merges behind (#195–#203); the hook printed
  Phase 10's close-out `STATE.md` while Track A sat at Blocked 47. Caught by Start step 1.
  **Again 2026-10-18 (C2 scan):** the main tree at #211, 15 merges behind (#212–#226); the hook
  printed B2a's close-out. Caught by Start step 1. Same session, a stale doc of another kind:
  `docs/LITERATURE.md` §0 says scholarly hosts are blocked, and `WebFetch` read eight arXiv
  abstract pages (`trackA_force/lit-C2.md` marks them [A]).
  **Again 2026-10-24 (C2p close-out):** the main tree at #240, 160 commits behind (#241–#268);
  the hook printed A5's register `STATE.md` while C2p sat at Blocked 109. Caught by Start step 1
  (`git show origin/main:STATE.md`). The largest lag so far; the hook fix is still the user's.
  **Again 2026-10-06 (after #156):** still at `6abbcb8`, now 5 merges behind (#152–#156): the
  five sessions in between each read `origin/main` and none fast-forwarded the main tree. The
  hook printed R6's `STATE.md` again; Start step 1 caught it, and the main tree was fast-forwarded.
  **Again 2026-10-11 (10.5, after #193):** 27 commits behind (`d7bebf7`, #189); the hook
  printed Stage 3's close, Blocked 37 open, when the user's prompt named Blocked 39. Caught by
  Start step 1 (`git show origin/main:STATE.md`); the hook fix is still the user's.
  **Again 2026-10-13 (1e close, after #194):** the same `d7bebf7`: the 10-11 session read
  `origin/main` and did not fast-forward the main tree, so the hook printed #189's `STATE.md` a
  second time. Caught by Start step 1; the main tree was fast-forwarded (`git pull --ff-only`) at
  the cleanup step. Rule: the session that removes a merged worktree also fast-forwards `main`.
  **Again 2026-10-14 (Track A's opening, after #200):** the main tree at `edc8e8c` (#194), 21
  commits behind; the hook printed Phase 10's close with Blocked 40 undecided. No session since
  10-13 removed a worktree (refused by the permission check), so the rule above never fired.
  Caught by Start step 1; the main tree was not fast-forwarded (another session may be in it).
  **Again 2026-10-15 (A1a's batch, after #204):** still `edc8e8c`, now 30+ commits behind; the hook
  printed 10-11's `STATE.md`. Caught by Start step 1 (`git show origin/main:STATE.md`). The
  cleanup command this time includes `git pull --ff-only` and goes to the user.
  **Again 2026-10-15 (A1b, after #205):** still `edc8e8c`; the hook printed 10-11's `STATE.md`.
  Caught by Start step 1 (`git show origin/main:STATE.md`); the pull is still the user's.
  **Again 2026-10-20 (A3's close, after #237):** the main tree at `f99d01b` (#211), 26 merges
  behind; the hook printed B2a's close (Blocked 55) when the prompt named Blocked 75. Caught by
  Start step 1; the session read `origin/main`'s `STATE.md` from the worktree. The main tree was
  not fast-forwarded (another session may be in it); the pull is still the user's.
- 2026-10-13 (B-pre): `claims/registry.json`'s `P-ST1` says twice that its activations and Phase 2's
  projectors "do not exist in this repository"; both have been on disk since 2026-08-31
  (`data/phase12/*/ov_projectors_*`, the v1 sweep). The registry is not edited outside a
  registration, so the stale line stays; `p7_motifs/status-7.md` "B-pre (2026-10-13)" is where
  the current fact lives. Rule: a registry note about what exists is checked against the disk
  before it is acted on.
- 2026-10-11 (10.5): a card open thread outlived the work that answered it. `status-10.md`'s
  card said "no row here is re-read on" 1d's tie-free level-set HDBSCAN, written 2026-10-01;
  R0–R9 (2026-10-05 to 10-09) read every row on c2a–c3x, which are built on that tree
  (`design-10.md` "c2a"), and each of their sessions re-stamped the card without touching the
  thread. Found only because the close-out had to give every thread a home. Rule: when a
  unit answers a card's open thread, the same commit says so on the thread; the stamp checks
  that someone looked, not what the threads say.
- 2026-09-24: `handoff-10.md` said its fixed guard `pgrep -f 'python -m
  tools.run.stage0_chunk'` "now matches only the python process". Run inside
  one `bash -c` with the rest of the block, it matched that shell and printed
  "DRIVER ALIVE" with no driver. A guard's own fix was not tested the way it is
  run. `[p]ython` in the pattern matches the driver, and the pattern's own
  text does not match it.
- 2026-09-23: STATE.md and `handoff-10.md` said Stage 0 chunk 1 "was killed:
  no runs done". The box had suspended; the process resumed and ran on. The
  next session was told to relaunch, and would have started a second chunk
  beside the live one. `pgrep` before launching found it. A process that went
  quiet is not a dead process: check `pgrep` and the log, not the last note.
- 2026-09-22 (archive batch): `INDEX.md` listed 3 cited-but-absent `.md` files,
  found by hand. A lint pass found 95 dangling citations of 15 names, and two
  of them were plain wrong paths (`MATH_INDEX.md` gave `p5c_unclustered/` for
  a file in `p5_single_mstate_analysis/`; a path split across a line break in
  `status-2.md`). Now lint rule `cited-md-path` + `archive/MOVED.md`.
- 2026-09-22: STATE.md's move note planned for a new *local* box (rebuild conda,
  re-download HF cache). The new box was a cloud container where conda channels
  and `huggingface.co` are blocked and 22 GB is free. Check the box before planning for it.
- 2026-09-22: the handoff said PR #60 was open (it had merged), that "no
  Phase-1 timing exists anywhere" (every `manifest.json` has
  `wall_time_seconds`), and set a battery-hash check that could not pass
  (the v1/v2 rule in `core/prompts.py` forbids it). Each cost an investigation.
- 2026-09-20: `7717fa3` "CI on main is red, and the handoff said it was green";
  `4025669` the handoff was wrong about where #59 landed; `69b0cfe` "the
  handoff was stale in three places, one of them a missing finding".
- 2026-09-12: §3.15 still ended on an open hedge the next commit had closed.
- 2026-09-09: `cf700f9` corrected a git line the commit before made stale.
- At least nine commits in the history exist only to correct a handoff.
- 2026-09-24: Phase 3's headline null (decoder→V 0.484 / 0.501) has been
  quoted in `INDEX.md`, `README.md` and `design-7.md` since April, and the only
  Phase 3 runs on disk hold an error where that number should be
  (`archive/p3_crosscoder/status-3.md` "Runs on disk"). A result without a named
  run directory cannot be re-checked. The card sessions have now found five
  runs that were unrecorded or cannot be produced from what is on disk.
- 2026-09-24 (phase review session 6): `P-I5`'s target (§3.32, 2026-09-16)
  was chosen from `status-8.md`'s 2026-09-11 table as "70m's `L7H8`
  analogue". A later section of the same file (2026-09-13) had already found
  70m has no relay-fed matcher. The reader cited one section of a file that
  its own later sections contradict. The same file's "Reproducing" also
  undercounted which runners take `--probe`, which one `grep` settles. Both
  were found only because the card session reads the whole status file.
- 2026-09-28 (1d item 3): the session prompt said the attention-null run
  "has finished (four JSONs)"; the directory held one, `calibrate` stopped at
  126/384, the other two never started. Start step 3 (check the tree) caught
  it before any report was written against a missing calibration.
- 2026-10-01 (1d Blocked 11″): option (a) was quoted at "~7 h" in `STATE.md`,
  `design-1d.md` and `status-1d.md` across four decisions (#108 to #126). The
  figure was `attention_null`'s (the model's block on every draw); the
  admission null it would replace is a Gaussian draw, ~12 min a pass on v1.
  Found only on opening `admit.py` to build it. The same session found that
  `STATE.md`'s "Now" cell (~30 KB, one table row) was the only record of the
  user's 2026-09-25 directions for 1d: a 150-line cap counted lines, not bytes.
  Moved to `status-1d.md`. Rule: a cost carried into a decision names the
  code path it was measured on.
- 2026-10-05 (Phase 10 re-read design): `design-1d.md` "Scope" (#143,
  written to answer a review finding) said F1 "needs a full partition" and
  put A0 and F12 out as well. Opening the readers showed all three use only a
  clustered / noise split (`label_permutation_null` over a binary label), so
  they can be re-read. Nobody had opened the readers. Same rule as the cost
  line above: a claim about what code needs names the function it read.
- 2026-10-05 (Phase 10 re-read, R0): `design-10.md` (#144) said the
  definition's 62 / 810 counts are on "T2's union over all 18 checkpoints".
  They are on unit 2's token set (`token_sets.json`, the union over 10 seeds
  and 40 re-inits), which also drops each prose passage's first `.`. Found by
  opening the run script and a record's `kept_from` before the first pass. No
  run was wasted. Rule: a claim about which input a number was computed on
  names the file and hash it read.
- 2026-10-21 (S1 unit 3, `/challenge-pr` on #245): unit 2's merged sentence "the OV families
  read the null through 256" was false for `ov_write` and `ov_cplx` (ρ 0.9935, 0.9975, both
  below their bands), and unit 3 built "QK leaves the null a step before OV" on it without
  reopening `r1.json`. The headline then reached the card, PROJECT, ROADMAP and STATE. Rule: an
  ordering claim between two records is checked against both records, not against one record
  and the other's prose.
- 2026-10-21 (S2 unit 1, the session's start): the user's prompt read "Blocked 86: <your
  letters>" with the placeholder unfilled. Looking for 86's options, `grep "^8[0-6]\. "` on
  `STATE.md` found nothing, and the session told the user that Blocked 86 "has no entry in STATE"
  and asked only arm (b)'s question. STATE packs decided entries onto one line with " · ", so
  80–87 begin mid-line; 86 was there, with a second part (scope) not asked. Corrected to the
  user within the hour, and the scope asked. Rule: **an absence claimed from a search is checked
  with a search that cannot miss the layout (`grep -o "86\. .\{0,200\}"`, or open the
  section) before it is said to the user.**
- **2026-10-07, the start hook again printed an old `STATE.md`** (#156's, which
  still said "Blocked 28 open, U2's rule unfixed"): the main tree was 8 merges
  behind `origin/main`, and the hook prints the main tree's file. Caught at
  Start step 1 by comparing with `git log origin/main`; read from
  `git show origin/main:STATE.md`. Third instance; the fix (the hook printing
  `origin/main`'s copy after a fetch) is a `.claude/settings.json` change, so
  it is the user's (Blocked 4's reason).
- **2026-10-07, a solo timing extrapolated to a pool** (1e U2): one long run
  took 143 s alone, ~700 s each with 14 workers (memory-bound n × n float64
  arrays), so the "~25 min" first estimate was 1 h 50 min. No run wasted.
  Rule: time the first pool wave, not the solo first cell, before quoting a
  wall time (`docs/compute_profile.md`).
- **2026-10-08, a card line simpler than its own table** (1e, building the
  page): `status-1e.md`'s card said the token-specific part "ascends in L1–16
  only from 16000"; the table beneath it (and `report.json`) has L9–16 from
  4000 and L1–8 at 64–128 too. `STATE.md` repeated the card. Found only
  because the page drew the grid from the report, not from the prose; and the
  first fix was itself incomplete (it missed L1–8's 64–128) until
  `/challenge-pr` on #165 counted the cells (finding 1). The same review found
  "most heads" for "more heads than not" (2 of 13 windows had a majority) and
  an R² range quoted from 6 of 18 steps. Rule: a summary line that names
  windows is checked against the table it summarises, and a page reads the
  report, never the card (`p1e_energy_field/page.py` refuses a count mismatch).
- **2026-10-10, the start hook's `STATE.md` five merges old again** (F13): the main tree sat at
  #181 while `origin/main` had #182–#186; caught at Start step 1 as on 2026-10-07. Fourth
  instance; the hook fix is still the user's (`.claude/settings.json`).
- **2026-10-16, the start hook's `STATE.md` 17 merges old** (A2's opening): the main tree sat at
  #194 while `origin/main` had #195–#211; caught at Start step 1 and the main tree fast-forwarded
  (`git pull --ff-only`, clean). Fifth instance; a closing session's last step could fast-forward
  the main tree, but the hook fix is still the user's.
- **2026-10-18, the start hook's `STATE.md` 14 merges old** (the user's check-in): the main tree
  sat at #211 while `origin/main` had #212–#225; caught at Start step 1, read from `origin/main`.
  Sixth instance. The main tree was not fast-forwarded, because B3 unit 2's batch was running
  from `../Mets-work` with data in the main tree. The hook fix is now a `docs/ROADMAP.md` §5 row.
- **2026-10-20, the start hook's `STATE.md` 27 merges old** (A5 unit 1): the main tree sat at
  #211 while `origin/main` had #212–#238; caught at Start step 1, read from `origin/main`, and
  the main tree fast-forwarded at the unit's end (`git pull --ff-only`; only untracked `data/`).
  Again. The same opening prompt said "Blocked 76 decided (<a/b/c>)", an unfilled
  placeholder: Claude asked rather than take the recommendation (the user chose (a)). Also a
  wasted call: the gate run from `../Mets-work` read `data/` under the worktree (empty) until
  `METS_DATA` pointed at the main tree's; `a1a.DATA` defaults to the code's own tree.
- **2026-10-20, the start hook's `STATE.md` one merge old** (A5 units 2–3): the main tree at
  #238, `origin/main` at #239; caught at Start step 1, read from `origin/main`. **Again the same
  day** (A5 close): main tree at #238, `origin/main` at #240, two merges; caught at Start step 1,
  and the main tree was fast-forwarded. A second stale kind in the same session: three tests
  asserted that the real ledger directory is empty or absent, the right guard only while it was;
  the first real record failed all three. Rule: a guard states its invariant (no record for *this*
  prediction), not the state of the world when it was written.
- **2026-10-18, a "blocked" that was a setting** (the same check-in): `docs/ROADMAP.md` §6 said
  Hugging Face downloads are blocked from this machine, so A5 on seeds needed steps "fetched
  elsewhere". One `curl` on the refs API answered (all 154 steps per seed); `HF_HUB_OFFLINE=1`
  is the scripts' setting. The cloud container's block had been carried over to the local box.
  Rule as before: check the tree (or the network) before planning around a doc's "cannot".
- **2026-10-10, a frame named for what it is not** (F13): `handoff-10.md` Stage 3 and
  `docs/readings/2411.04990.md` §8 said `core/ln_frame.py`'s Gram *is* the paper's `⟨Qx, Ky⟩`
  geometry. It is `LN(x)·LN(y)`: no `W_Q`, `W_K`, and in Pythia rotary makes `⟨Qx_i, Kx_j⟩`
  depend on `i − j`, so it is not a distance at all. Found by opening the module before writing
  the rule; the rule does not run it (Parked). Rule: as the 2026-10-05 lines above, a claim that
  a module computes X names the function and is checked against it.

**Why it keeps happening.** The same fact was written in 3–4 places
(`PROJECT.md`, `status-N.md`, `handoff-N.md`, `INDEX.md`); updating one left the
others wrong. `PROJECT.md` grew to 485 KB (~120k tokens) — too big to read, so
it got skimmed, so errors survived. The update was a thing the user had to ask
for ("update all the MD files"), and which files was never defined.

2026-10-23: **C2's close-out claimed "every Parked item carried or dropped" and missed four.**
The sweep grepped for "Parked"; three deferrals lived in `referee-C2.md`'s answers as "at the
close-out" (m15, m19, m25), one as "C5 or C2's close-out" (M5), and `lit-C2-unit1.md` Parked 2
had been sent to unit 3b, which never picked it up. Found by `/challenge-pr` on #262. Rule: a
close-out sweeps for every deferral form (`grep -n "close-out\|carried to\|Parked"` over the
phase's files) and checks that each item sent to a unit was closed there.

2026-11-07: **`docs/battery_consumers.md` said "No reader takes the library yet" after U2 had read
it** (the prompt library's close-out). U1 wrote the line as a forecast ("the first is T5 U2's
re-read"); U2 built the reader and updated its status, STATE and the roadmap, not the consumers
table that design-L.md's "Fixed now" names as the reader list. Found by the close-out's read of
the file. Rule: a unit that adds a reader of a shared input adds its row to that input's consumer
table in the same commit; a forecast line ("no X yet; the first is Y") is a line Y must edit.

2026-10-30: **the startup hook printed a `STATE.md` nine days and ten merges old.** The hook reads
the main tree's file, and the main tree sat at `f22cf52` (2026-10-20) while `origin/main` was at
`0c3a0d4` (2026-10-29): work happens in `../Mets-work`, the user merges on GitHub, and nothing
pulls the main tree. Start step 1's age check caught it, and the session read `git show
origin/main:STATE.md` and then the open PR's branch. The same session appended a design section
with a heredoc and resolved a LESSONS conflict with a Python script, against the Edit-tool rule.
Rule: **the hook should print `git show origin/main:STATE.md` after a `git fetch` (a settings
change, so the user's), and until then the age check is not optional.**
Again the same day, the next session (T5's proposal): the hook printed the 2026-10-20 file, and
the newest work was on an unmerged branch (`claude/t2-close`), so even `origin/main`'s STATE was a
PR behind; caught by the age check, the hook not yet changed.
Again 2026-11-01 (U3's revision): the main tree 58 commits behind (#290–#300); the hook printed
the 2026-10-30 file (Blocked 122) while the prompt named Blocked 130. Caught by the age check; the
main tree fast-forwarded; the hook not yet changed.
Again 2026-11-02 (U3's first read): the main tree one merge behind (#301); the hook printed the
file that said "next: Blocked 130, yours" while the prompt said U3 runs. Caught by reading
`git show origin/main:STATE.md`; the hook not yet changed.
Again 2026-11-02 (U3's split): the main tree two merges behind (#301, #302); the hook printed the
file that said "next: Blocked 130, yours" while the prompt said U3's split runs. Caught by the age
check; the main tree not moved (another session may use it); the hook not yet changed.
Again 2026-11-02 (U3's split, the batch): the main tree four merges behind (#301–#304); the hook
printed a file with no Blocked 131 while the prompt decided it. Caught by the age check; read from
`origin/main`; the hook not yet changed (a settings change, the user's).
Again 2026-11-02 (U4's design): the main tree 22 commits (#301–#305) behind; the hook printed
"next: Blocked 130, yours" while the prompt asked for U4's design "using U3's crossings and
split", which that file did not hold. Caught by the age check; read from `origin/main`. Fifth
instance in four days: a hook that prints `git show origin/main:STATE.md` after a fetch would end
it (a settings change, the user's).
Again 2026-11-03 (Blocked 132): the main tree 25 commits (#301–#305) behind; the hook printed
"next: Blocked 130, yours" while #306 already held Blocked 132. Caught by `status.sh` listing #306;
read from the PR branch. Sixth instance. The same day #306 was merged at 11:49 while the freeze
commit (`5307da9`) was pushed to its branch at 11:58, so `main` held the proposal without the
freeze and its STATE still said "Blocked 132, yours"; the new hook's first run named the branch.
**Fixed 2026-11-03 (the user's request):** the hook runs `scripts/hooks/session_state.sh`, which
fetches, prints `origin/main`'s STATE.md (not the tree's), says how far this tree lags, and names
every unmerged remote branch that changed STATE.md, those lines first. It takes effect in the main
tree after one fast-forward; until then the old hook runs.

Again 2026-11-15 (training symmetry §8): `MATH_TRAINING_SYMMETRY.md` §3 gave Pythia's weight
decay as 0.01, copied from `design-T5.md`'s optimizer row, which is another model's card; C4 U1
had already corrected the same number in `design-C4.md` (0.1, Pythia's config), and the Pythia
paper's table itself prints 0.01. Caught because a zero-gradient direction, read against the
stated decay, shrank ten times too fast; the session's first decay figures (built on 0.01) were
wrong and were redone. The same reading showed `c6_schedule.lr`'s cosine has the wrong floor
(immaterial to 20 000; `status-C.md` "Corrections received"). A hyperparameter quoted from a
document is checked against the config, or against the weights where a null direction exists
(`tools/ts_weights.py` "clock"). The correction line this session then wrote said every C-track reading
used the schedule at ≤ 20 000 without opening `c6_schedule.py`, which reads to 143 000; and the
symmetry table was labelled "solved" with two families missing (`/challenge-pr` on #354,
findings 1 and 2). A claim about what a file reads is checked by opening the file.
- 2026-11-25 (C4′ (d)+(f) U2b), a deliberate stop read as a silent death: the user stopped the
  U2b batch at Ft step 481 ("stop all computations, we will begin again tomorrow"), and that
  session killed the detached batch by hand. It wrote nothing to STATE or the logs, and said it
  would record the stop "once U2b finishes". The next session found a run with no `.exit` file
  and no live process. It inferred a session-bound death from timestamps and wrote that cause,
  "≈ 8.5 h lost", and a wrong rule about the `runner` template into STATE, `status-C.md`,
  this file and #377. `/challenge-pr` on #377 found it in the earlier transcript (finding 1).
  The template had in fact survived the runner being stopped. Rule: **a deliberate stop of a
  run is written where the next session looks (STATE's line 3, or a `STOPPED` file beside the
  run's log) before the session ends; a run found dead is checked against the last session's
  transcript before a cause is written.**
- 2026-11-25, C4′ (d)+(f) U3c (#378, `/challenge-pr` finding 2). `status-C.md` cited P-SCH1's
  scoring (Blocked 157 (a), decided 2026-11-15) as a precedent already followed. The commit the
  user was to make never landed, nor did Blocked 168's five sentences, so four falsified P-SCH
  entries had nothing on the record. A decision whose action is the user's drops out of sight
  once its Blocked line says "decided". Rule: **a decided item whose commit is the user's stays
  open in STATE until `git log` shows the commit, and the next item of the same kind names the
  backlog.**
- 2026-12-02 (#420, `/challenge-pr`): Blocked 189's "Still yours: whether to delete" a 5.0 GB
  directory, and `status-C.md`'s "left in place", stayed for two days after the user's "Delete it
  (Recommended)" and the deletion (`7ed1468`, 2026-11-30); the commit updated neither. The audit
  then found the directory gone and first wrote "presumably deleted by the user": an absence
  recorded as a guess, when the commit log held the decision. Rule: **an action taken on a
  Blocked item updates that item and the status line that names the thing acted on, in the
  same commit; and a check that finds something gone searches `git log` for why before
  writing a cause.**
- 2026-12-02 (CodeRabbit on #426): Blocked 197's recommended option (a) put "C4′ (e)" beside the
  paper as new work (≲ 1 GPU-h), but (e) closed 2026-11-23 (ROADMAP §8 C4′'s closing line,
  `PROJECT.md` §3.87). The option was written from the row's candidate list, not its status
  line. Fixed at (n1)'s close-out. Rule: **an option that names a ROADMAP item quotes that row's
  current status (open, closed, dropped) before pricing it.**
- 2026-12-05 (B7′'s close-out): ROADMAP's B7′ row still read "Opened 2026-10-25 … not frozen,
  Blocked 114" after the freeze, a failed gate, a reserve, recorded arms and the read (units
  1–2, five PRs). Each unit updated `status-B.md` and STATE but not the ROADMAP row. Nothing
  acted on the stale row. Fixed at the close. Rule: **a unit that changes a ROADMAP item's status
  (frozen, gated, read, closed) updates its row's status line in the same commit.** (The first fix left the row's opening
  "not frozen, Blocked 114"; `/challenge-pr` on #457, finding 3. `CLAUDE.md` Stop 6 asks for a
  ROADMAP edit only when a phase closes; widening it is the user's, proposed on #457.)
- 2026-12-05 (S4′ U0's session start): the start hook printed `origin/main`'s STATE (last updated
  12-02, 33 PRs behind), because the live STATE sits on the stack's tip (#464) and the user has
  not merged the stack. Its `[session_state]` lines did list the branches in flight, but the
  printed body offered 202 as "what next", which was decided days ago. The session read the tip's
  STATE by hand (`git show origin/<tip>:STATE.md`) before acting. Rule: **while work stacks
  unmerged, read STATE from the stack's tip, not `main`**. The hook could print the tip's STATE
  when the newest in-flight branch contains all the others. That is a hook change, so it is the
  user's (proposed in STATE "Hazards").
- 2026-12-06 (C8′ (o′) U0): (o)'s Parked 1 and Blocked 199 (c), written at (o)'s close, named A0
  at 320 and 384 as "the late arms' own schedule with no overshoot" and ruled B_K out. Each arm's
  `meta.json` and `train_log.jsonl` say the reverse: every arm runs flat at the peak like B_K, and A0
  is on warmup at a fifth of the rate. The claim had been offered to the user as option (c) of a
  decision. It was caught only because the session opened the logs before writing a reader. Rule: **a
  design that names a control arm quotes that arm's schedule from its `meta.json` or log**, not
  from a status file's description.
- 2026-12-08 (C8′ (s1′c) U0): ROADMAP §10 45 and `design-C8ps3.md` said BKM_3's re-run
  (`c8p/pearly/BKM_3`) "saved only its 256 state", so (s1′c) needed a 45-min re-run first and was
  passed over for (s2⁵) on 2026-12-07 as too long for the session. Its `ckpt/` holds all eight
  states 256–352 (2.1 GB, 288 differs from BKM_3's); `c8pn2_train`'s `SAVES` gives them to every
  BKM_3 run. The claim was a costing written without a `ls`, and it moved a choice. Rule:
  **a cost that turns on what exists on disk lists the directory in the same commit** (and the
  pick it moved is named when the claim is corrected).
- 2026-12-08 (C8′ (s1′e) start): STATE's Blocked 225 read "… late never. **Recommend**", with no
  option. `git log -p` shows the clause shrinking over three same-day edits of the line:
  "**Recommend (b), revised.**" (`7ddf9bc`) → "**Recommend.**" (`475fa55`) →
  "**Recommend, after (warm″) (≈ 1 h).**" (`79f8685`) → "**Recommend**" (`e3c15f6`). (warm″) had run,
  and `draft-C8-paper.md` says it adds one sentence to (b), revised, so the recommendation had not
  changed; only its words were cut. A user reading STATE alone would have seen a decision with no
  recommendation. Rule: **an edit that shortens a Blocked line keeps its "Recommend X" clause
  whole**; cut the evidence, not the recommendation.
- 2026-12-16, C8′ (s3p), (s3q) (one 8-hour session). Times written into docs were guessed, not read off the
  clock, three times. Two re-reads were stamped "≈ 10:00" and "≈ 10:10" when they ran at 09:35 and 09:37
  (fixed in `66f315af`). A post hoc beside was stamped "11:40" when its record was written at 11:13 (fixed
  the same hour). A wrong time in a status file misorders a re-read against the run it pins. Rule: **a time
  written into a tracked doc comes from `date` or the record's mtime (`stat -c %y`), read in the same
  step**; never from a running estimate.
- 2026-12-17, the decisions session (#487), **the same slip the next day, five times, every one late by 7–23 min**.
  The design said it opened at 09:50, but training started at 09:42. The X19f amendment was stamped 09:55, but the read was written at 09:50.
  The decisions were stamped 09:40, but the commit recording them was pushed at 09:33. Read literally, three of these put
  an event after the thing it was meant to precede; the true order was fine. `/challenge-pr` caught it from the push
  log. The rule above was known and not followed: the times were written from memory while drafting. Rule unchanged;
  **a "pushed / read / opened" time is copied from `git log --date=format:%H:%M:%S` or `stat -c %y` output in the
  same tool call**. A lint that compares written push times against the push log is a candidate (`docs/EXTENDED_STATE.md` §6).
  **Built 2026-12-19:** `tools/lint_repo.py` rule 14 (`written-commit-time`, tier 0): a "committed / pushed HH:MM"
  written beside a commit hash must match git's committer time (committed: the same minute; pushed: 0–5 min after).
  It checks only times written next to a hash (8 in the repo when built, all matching); "the decisions were stamped
  09:40" with no hash on the line is still the rule above's, not the lint's.
  **Again 2026-12-19 (X19a⁗):** the design was written "Opened 2026-12-19 16:14" from no clock; its freeze commit
  `6e13a66c` is 16:13:02, so the written opening came after the freeze. No hash on the line, so rule 14 could not
  see it. Corrected to the commit's time at the close. The rule stands: read `date` in the same call.

**The rule now.** One startup file, `STATE.md`, capped at 150 lines and
**overwritten** each time (never appended). Each fact has one home; other files
point to it. Updating it is step 1 of the stop protocol, not a request.
A correction to an earlier phase is also routed to that phase's status file
(`## Corrections received`), where its card's staleness hash sees it.
Status: 📋 routing in `CLAUDE.md` Stop step 2; ⚠️ nothing checks that it was
done (a warning lint is proposed in `docs/PHASE_REVIEW.md`); 📋 protocol in `CLAUDE.md`; ✅ size cap by `tools/lint_repo.py`;
✅ `STATE.md` printed at session start by `.claude/settings.json`'s hook.

## 2. Instruments that degrade silently instead of refusing

**What happens.** A missing dependency or input makes code write a
well-formed but empty/zero result. It looks exactly like a real result.

**Instances.**
- 2026-12-28: **one token stood for all of them.** The early-steps theory took each state's norm from token 0,
  which attends only to itself and is the largest (the mean was 0.63–0.73 of it). No error, plausible numbers; found
  only when a shift norm missed by 2.5 × and the initial network was measured term by term. In the same unit a
  diagnostic run beside a 410m-size training run killed it for memory (`docs/EARLY_STEPS.md` §5).
- 2026-12-28: **a fallback turned a failed test into a pass.** `cone_collapse` re-runs in full dimension any layer
  that reads split under 64 PCs; with n ≤ d the full test cannot fail, so 54 layer-states of 410m's embedding at
  steps 0–512 were counted as "cone collapse" for four months, and `status-1b.md` said the pilot "tested the top 64
  PCs". The record carried `cone_escalated`; no summary counted it. Found by an independent rebuild (the 12-28 audit).
  A fallback's count belongs beside the headline it changes.
- 2026-12-27: **X19t: an energy-weighted share was carried by one eigenvalue, and a guard measured size for
  movement** (found by `/challenge-pr` on #496, before merge). "Independent tokens give attractive heads": one
  positive eigenvalue held 0.97 of |λ|² and the rest was repulsive. "Heads idle": norm growth read idle on heads
  that had moved as much as the arm read "kept". Both frozen rules returned words; neither was looked under.
  Now `x19t_bulk.py` reports E2 without the largest eigenvalue and the movement; Pythia's series was checked
  (3–6 %, unaffected). Same review: `x19t.train` skipped any finished record, whatever code or data had
  made it; it now goes through `core/record_load`.
- 2026-12-27: **two new runners died at their first record's write** (the refusal working, the testing not). X19t's
  `train()` handed `write_record` a `None` loss at step 0; X22's `gate()` named a text key in `require=`, run before
  `check.sh` had linted it. Nothing scored was lost. Both tests had covered the arithmetic and never the write. Now
  `tests/test_x19t_smoke.py` runs `train()` through the writer and `tests/test_x22_step0.py` runs `draws()` and
  `read()` on fakes through it. A third such death: a check that a runner's write path has a test.
- 2026-12-24: **a 4-day chain was launched with a resume path never run, and without the design's lost-arm rule.**
  X19d at 160m: `train` loaded the whole saved state onto the card and kept it, so every resume ran out of memory
  (found by restarting on purpose at step 11); the design said "a diverged or refused arm is reported as such and
  the others go on", and the chain's stages and `read` did neither (`/challenge-pr` on #494). Both were fixed with
  20 minutes lost. Rule: **before a multi-day run is left, kill it after its first save and resume it, and check
  each sentence of the design's exit rule against a stage or a branch of the reader.**
- 2026-12-15, C10 U3: S2's hook (Track S, 2026-10-21) was checked against the model only at steps 0 and 8000,
  and every later unit using it (S2's own arms at 143000 among them) trusted it at the other steps. C10 U3
  re-ran the wiring check at each of its steps: at 143000 the hook reproduces the model only to 5.15e-4, above
  the placed 1e-4 (2–4e-6 at 512–4000), so the step refused. Separately, the same runner overwrote its arm's
  per-head size summary with the plan loop's edit sum (`rec["sizes"]["t"]`), silently; the medians survive
  only in the weights-only `order.json`. Rule: **an instrument's known answer is re-run at every design point
  a new unit reads, not inherited from the steps where it was first checked; a record key is written once.**
  Then (CodeRabbit on #484): the frozen G1 ("at most 2 of the 8 cells") never said how a refused step's cells
  count, and the first reader applied it to the 6 it saw; it held here only because 0 + 2 unseen ≤ 2. Rule: **a
  gate over a fixed grid states, when it is frozen, what a refused cell counts as (here: labelled, the worst
  case); the runner refuses a step and goes on, not the whole run.**
- 2026-12-10, the session's stop script (`Mets_hdd_storage/s4p/stop_all.sh`): `pgrep -f "s4p_train train"`
  matched a lingering shell wrapper of this session, whose command text quoted that string, before the
  real trainer; the script would have killed the wrong process and left the trainer running. Found by
  printing the matched command line before first use. The (s3d) launcher's wait loop has the same
  unanchored patterns (they err toward waiting). Rule: **process patterns are anchored at the start of
  the real command line (`^…python -m module`), and a kill script prints what it matched before use.**
- 2026-12-10, S4′ U2 (`status-S.md` "Beside: what \"unstable\" reads on Hapax"): to ask whether the frozen
  stability rule read Hapax's yardstick (plain held-out loss, which includes the 29 % of targets Hapax never
  trains on) rather than its objective, I computed the rule's statistic on 16 of the run's 322 saved
  checkpoints. It gave 2.6 % on the kept targets, and I wrote "stable on its own objective", put a
  recommendation to the user (Blocked 235 (b)) and a LESSONS rule on it. On all 322 checkpoints it is
  7.1 %: the sample missed the spikes, and the run is unstable on both yardsticks. Caught within the
  hour (CodeRabbit had asked for the "16 sampled" qualifier). Rule: **a rule's statistic is computed on
  the rule's own grid before anything is concluded from it; a max over a subsample is a lower bound.**
- 2026-12-03 (`claude/coloc-schema`): a schema test built every record in one module-scoped fixture; `mutmut` maps each function to the tests that call it during its stats run, so every function the fixture called was credited to the first test (`[anchor]`), and each mutant ran against a test that never read its keys. The kill count came out 92 instead of about 190, with no error. Rule: **a test written to kill mutants builds its input inside the test** (no shared module- or session-scoped fixture), and its kills are checked on a named mutant before being counted.
- 2026-12-02, mutation testing of `core/adjudication.py` (#433, `/challenge-pr` finding 1): two
  mutants of `adjudicate` wrote their record into the default ledger of mutmut's copy
  (`mutants/claims/adjudications/T-OK1.json`). From then on the real-ledger test failed for every
  later mutant it covered, so those mutants read "killed" whatever they changed: 23
  `load_adjudications` mutants, among them dropping the sort keys its own comments call
  load-bearing. The tally (609/626) looked clean, and so did `mutation_check`. A fresh-context
  review found it by noticing an accepted-elsewhere encoding mutant reported killed here. Rule:
  **a mutation run's harness must not let one mutant change another's tests' inputs. Tests get a
  scratch default for every shared path a mutant could write to, and the checker fails on stray
  files there.**
- 2026-11-27, C8 U2 (`status-C.md` "C8 unit 2"; `design-C8.md` "U2 as frozen"): three parts of the
  design's sharpness instrument did not hold when tried before any λ, and none would have refused.
  (1) The design's power iteration, shifted to find the top *algebraic* eigenvalue, came back 4 %
  low after 40 steps on a planted quadratic with a dominant negative eigenvalue (gap ratio 0.93).
  It reported a well-formed number, so Lanczos replaced it. (2) The first HVP gate ran on Pythia's
  released step143000 with random directions and failed (fd 0.39, sym 0.17). It was not the code:
  an fp64 finite difference agreed with the HVP to 1.6e-5. fp32 itself is off by 7e-3 there, along
  the top direction. The gate was moved to step128/256/512, the arms' regime, and fp32's claim was
  narrowed to them. (3) The design's 2048-token double backward ran out of memory once the desktop
  had taken its ~2 GB of the 10, so CTX became 1024. Rule:
  **an instrument's gate runs on states of the regime it will read, with directions that load the
  quantity measured; and an eigen-solver's gate includes the spectrum shape that defeats it
  (dominant negative, small gap).**
- 2026-10-14, Track A A1a re-gate, a progress log that hid the failure: each sweep line printed
  only the *min* T_proj/T, and every one read 0.913 or more, so the log read as a pass. The bar
  is two-sided, and the 7 gated cells outside it are all overshoots (to 1.344, step 143000,
  blocks 20–22); only the JSON showed them. Rule: a progress line prints the gate's own test
  (both ends and the count outside the bar), and the run ends by naming the failing cells; the
  JSON is the record, the log is never read as one (`a1a_gate.sweep` now does both).
- 2026-10-14, the same run, a pool that oversubscribed: 8 `ProcessPoolExecutor` workers each
  ran OpenBLAS at its default 16 threads on 16 cores (load ~110). Said to take ~10 minutes and
  run on the GPU; it took 1h52m on the CPU (the gate is synthetic numpy; only A1a's real pass
  is the GPU's). The first fix (set `OPENBLAS_NUM_THREADS` around the constructor, as
  `arch_null.py` does for `mp.Pool`) did nothing: the executor starts its workers at the first
  submit, after the variable is restored. Now `threadpool_limits(1)` in each worker's
  initializer: 8 jobs in 21 s against 124 s, values within 3e-11. Rule: a pool sets one BLAS
  thread *inside* the worker, and a pilot checks the load (≈ the worker count) and one job's
  time before the estimate is quoted; "GPU" in an estimate names the step that uses it.
- 2026-12-17, C5 X3g: the proposed page's cost (≈ 15 GPU-min, "M1u's 1.5 min × the extra
  texts") went through review on #483 and a freeze, but the design gives each of 10 657 pairs
  its own text: 3.3M tokens per arm per cell, ≈ 5.5 GPU-h with the dose curve. Found while
  coding, before any run; the user chose one text per (prompt, j) (≈ 40–80 GPU-min). Rule: a
  cost line counts the passes (sequences × length × cells) the design asks for, not a multiple of
  an earlier unit's wall time.
- 2026-10-14, Track B B1, the converse: the populated check refused any σ = 0, and the first step
  (1000) was refused, rightly, but on a real zero. `L5H2`'s attention weight a few tokens back is
  ~1e-7–1e-10, so the ± change there is under float32 resolution and A is exactly 0. (The first
  write-up said "softmax underflow"; `/challenge-pr` on #200 asked, and the weights are not 0.) The rule then needed a
  substitution (zeros held at the rounding floor), set after one record and before any verdict.
  Rule: a populated check asserts what a dead pipeline gives (non-finite, or silent where the
  readout cannot be silent: here the nudged token's own output), not a property the model may
  legitimately have; any "> 0" in a check names why zero is impossible.
- 2026-10-10, Phase 10 F13r: `C_id` (merge rank, beside) read "too few" in every cell. The added
  literal-space tokens have no merge rank (NaN), one kept in a record made its bin means NaN, and
  `band_mean` drops non-finite values without a word. The runner's populated check named one
  statistic (`C_f`), which was fine. Fixed (finite tokens only) and re-run before writing up.
  Rule: a populated check counts non-null values for **every** statistic the report labels.
- 2026-10-10, Phase 10 OV1d: the rule carried OV1's "dissolves" flag (kept share < 0.2) to every
  arm of a dose curve. On a flipped or control arm, low kept meant death; on `w+1` / `z+1` it
  means *merged* (death 0.09–0.26), so the report printed "dissolves" for the arms that collapse
  the groups (`status-10.md` §1.39 (iii)). Also, the matched measure `dc` was frozen without one
  probe of its spread: every arm sat at ~1 stream-size, so most matches became interpolations
  across one dose gap. Rule: a flag reused in a new arm set names the kind it means (death, not
  "not kept"); a matching axis gets one record's values before the rule freezes.
- 2026-10-06, Phase 10 R6w: the rule named L12, L24 and the layer mean as readings and required
  records readable at every step of a span, without counting how many such records exist. On c3
  that leaves L12 with 5 and L24 with 2 over 512–143000, and L24 with none over 64–512. The first
  run refused on the empty level (good). The thin levels would have printed labels, four of them
  unlike R1's (`status-10.md` §1.21). Rule: when a design fixes a record set, count it per
  reading level before the rule freezes, and name a minimum.
- 2026-10-05, Phase 10 R2: the ladder's check of c0 against the published F1 / F12 records
  matched units by (timestamp, run dir) and printed "0 of 0 units identical", which reads as a
  pass. The published records were made on the earlier WDS sweep, not Stage 0, so no key
  matched. Caught on reading the line; matched by run-dir name, 11,936 of 11,936 identical.
  Rule: a comparison reports how many units it compared, and zero compared is a failure
  (`p10_r2_ladder.published_check` now refuses on zero).
- 2026-10-02, a pool that hangs instead of failing: 1d unit 2's runner
  (`arch_null.py`) copied unit 1's fork pool, forked after torch's forward
  pass, and added KMeans (`ci2`). Every worker sat at load 0 for 10 minutes
  with no output and no error; it looked like a slow run. Unit 1 never hit
  it (no OpenMP in its workers); `gaussian_null.py` had used spawn all along.
  Now a spawn pool with one BLAS / OpenMP thread per worker, each job given
  its own cloud: 77 s per model. Rule: a fork pool after torch is fine only
  while the workers use no OpenMP; otherwise spawn. A pilot on one input is
  also how to find a hang: watch the load, not just the output.
- 2026-10-01, a guard on the input that did not cover its null: 1d's
  identity simulator refuses snapshots whose smallest `1 − cos` is below a
  float floor, but a nearly collapsed snapshot's matched-covariance Gaussian
  draws are as tight as it is, and one fell below float32 resolution. The
  level-set code refused (good), but the batch died at its first record, and
  the pool's traceback again did not name the input (the 2026-09-30 rule,
  not applied to the new driver). It now records the snapshot as skipped
  with the reason. Rule: a floor on an input bounds everything derived from
  it at the same scale (its null draws, its calibration), or is checked
  there too.
- 2026-09-30, a library's output: scipy 1.15's average linkage returned a
  tree that merged a node with itself (a tied co-association, 1d's vote
  rules; `status-1d.md` "Vote rules"). `consensus_partition` never checked
  the tree; `fcluster` happened to, and raised. The same tree reaches the
  visualisation's `consensus_order`, whose `except ValueError` turns it
  into an unsorted heatmap without a word. The batch died 24 of 48 in, and
  the pool's traceback did not name the record, so finding the input took a
  re-run under a wrapper. Rule: validate what a library returns when its
  failure has a shape (`is_valid_linkage`), and a batch job's error names
  its input.
- 2026-09-30, `tools/mutation_check.py --write` (#119): a test failing in
  mutmut's clean run left all 413 mutants "not checked", and `--write`
  rewrote the accept list from that run as `{}`, discarding 16 reviewed
  reasons (restored from a copy). It now refuses to write while any mutant
  is untested.
- 2026-09-25, Phase 1d's gate: a null draw where a method builds no partition
  was dropped as NaN, which silently raised the p floor. On the first real
  run, agglomerative at fine thresholds had 0 of 20 usable draws and HDBSCAN
  at L18 had 18 (floor 0.053 > alpha 0.05). Both "abstained", and the first
  write-up reported those abstentions as findings about the data. Caught by
  `/challenge-pr` on #98, then confirmed from the kept output. Rule: a gate
  whose reachable p floor exceeds alpha refuses under its own branch; an
  outcome the method cannot fail is not data.
- 2026-09-24 (phase review session 6): `check.sh lint | tail -1 && git commit
  && git push` pushed `3240dfe` with 2 lint errors, because the pipe returns
  `tail`'s status, not the lint's. Fixed in `47e1820`. Capture the exit code
  (`> file; rc=$?`) before gating a commit on it.
- 2026-09-24: `run_2d.py` nested the bandwidth scan under `modality` and ran it
  only with `--bw-scan`, but `p_value_p_t1` reads a top-level `stability` and
  skips heads without it. Scored on the runner's records, `P-T1` would have
  come back "need both arms: 0 candidates", which reads as a finding about
  the model. The unit tests fed the gate hand-built records, never the
  runner's. Found by reading the runner against the gate while swapping in
  the gate. Rule: test a gate on its producer's actual output
  (`tests/test_run_2d.py`), not only on fixtures.
- 2026-09-24: every gate run from a worktree partly tested `main`. 47 runners
  defaulted `METS_REPO` to the main tree and inserted it at `sys.path[0]` on
  import; collecting one test that imported a runner switched every later
  first import to main's copy. It surfaced only because a new test failed
  against the old `run_2d.py` while passing alone. Parked 2 had seen one symptom
  (a main-tree warning) on 2026-09-23 and deferred it. Rule: a default path
  is the file's own checkout, never an absolute path to another tree
  (`tests/test_no_hardcoded_repo.py`).
- 2026-09-24 (same runner): it adjudicated its own registered gates and
  printed `P-T1: <verdict>` per run, so a pilot could put the outcome on a
  terminal before anyone decided to look. A runner for a registered
  prediction now measures only, and an AST test forbids it calling a gate.
- 2026-09-22, #69: `/challenge-pr` could not run after `d5d6218`. Its
  `gh pr view … | awk …` step fails the skill's own `allowed-tools` (no
  `awk`), and `claude -p "/challenge-pr N"` then exits 0 with no output and
  no PR comment. Fixed by hiding the section in `gh`'s `--jq` (no pipe).
  After any review run, check the PR actually has the comment.
- `pair_agreement` — the project's only semantic instrument — wrote zeros into
  all 152 WDS directories while HDBSCAN was missing (§3.54.1). Survived the
  outage, the backfill, an audit and two literature passes.
- `hdbscan_labels.json` was `{}` in 152/152 directories (§3.51); `docs/AXES.md`
  listed it as present.
- `b55375e`: CLAIM-C's metric set was silently missing a dependency and the
  writer forged the missing field.
- Runners launched from a worktree silently import the main tree's code
  (`METS_REPO` default).
- The cross-phase pattern (§ "the cross-phase finding"): three phases produced
  clean uniform nulls forced by the instrument — a scoring term that can
  silently be zero still returns a ranked list.
- 2026-09-26, `run_1d.py`'s sub-experiment flag: `_REQUIRES` said `F` (the new
  merge-tree stage) needs nothing, but `process_layer` ran the full tuning
  grid (stage A) unconditionally before checking `stages` at all — only stage
  B was ever actually gated. `--subexp F` on real data took 2m51s wall / 39
  min CPU, not the sub-second cost F's own cost claimed. The unit test that
  would have caught it used a 30-token synthetic fixture where the wasted
  tuning pass was too fast to notice. Caught by timing a real run before
  writing the number into `status-1d.md` (standing rule "Empirical numbers
  get their producer re-run"), not by the test suite. A flag that claims to
  scope work down needs a timing check against real-sized input, not just a
  correctness test against a fixture small enough to hide the waste.
- 2026-09-28, 1d's page and report (item 3): both were built before the data
  existed and never rendered on it. On the real outputs the attention grid
  overflowed to 8 800 px (a grid item's `min-width:auto`), the page had no
  charset, and `summarise` reported z ≈ 1e13 on null SDs of float noise.
  Caught by looking at the page once and reading the report before writing
  it up. A viewer or report is part of the instrument: open its first real
  output, as for a batch.
- 2026-09-29, #110 follow-up: one shell call ran `sed … && cat >> test.py
  <<EOF … && pytest`. The `sed` failed on its delimiter, so the `&&` chain
  skipped the append, and the pytest in a *separate* line still ran and
  passed (32 = the old 27 + the 5 in a new file). I told the user the new
  collinearity test "hits the guard" when it did not exist. Caught at
  `git status` (the test file unmodified). Rule: after adding a test, see it
  fail without the fix before quoting it; and never put an edit behind a
  `&&` whose failure is easy to miss.
- 2026-09-29, 1d long prompts: `core/models.py` tokenizes every prompt with
  `truncation=True, max_length=512`, silently. `homer_iliad` is 562 tokens,
  so every stored run of it is its first 512, and no doc said so (found
  only because the long prompts needed the cap raised). The same day,
  `STATE.md` said 164 GB free where 72 GB was, which would have sized the
  long runs wrong. Rule: a length cap in an extractor records or refuses,
  never trims; and a resource figure in `STATE.md` carries its date.
- 2026-09-29: `tools/lint_repo.py`'s `PACKAGE_DIRS` was a hand-kept tuple that
  stopped at `p7_motifs`, so four of its rules had never read `p1d`, `p7d`,
  `p7e` or `p8`, and `pyproject.toml` did not declare `p1d_cluster_ensemble`.
  Both lists are now checked against the directories with an `__init__.py`
  (rule `pyproject-packages`). A lint's scope is an input too.
- 2026-10-08, 1e U1 (#165, Blocked 30 (b)/(c)): U1's GPU phase merged rows
  within 1e-6 using a float32 dot, but a CUDA float32 dot of 1024-d unit rows
  is only good to about 1e-6. So a row near a ridge could join another
  basin. The first-cell check against CPU float64 passed on (a) and (b)
  because step 143000 has few wells. (b) at step 2000 had 185 wells where
  float64 has 189. It surfaced only when (c)'s check fell to 0.9984 and U3
  refused on a negative persistence. Rules: a tolerance must sit well above
  the precision it is compared at; a check against a reference runs on the
  hardest cell too (most wells), not only the first; and a cheap full audit
  (`u1_audit`, ~9 s a record) beats a one-cell gate. (a) is audited after
  the fact.
- 2026-10-08, 1e U1 → U3: U1's well labels can skip an id (merged rows
  leave a mode with no row). U1's counts never noticed; U3's merge tree
  read the skipped id as a well no edge could join and looped to its
  bridge cap. A label array consumed downstream is made contiguous, or the
  consumer checks it is.
- 2026-10-08, 1e and 10 in one session: R1's ladder ran with default BLAS
  threads (16) beside a GPU job whose float64 finish was also on the CPU,
  and the load reached ~80 on 16 cores. Both slowed down. Concurrent jobs
  set `OMP_NUM_THREADS`/`OPENBLAS_NUM_THREADS` explicitly.
- 2026-10-10, #181 (`/challenge-pr`): the runner-batch counter read only the
  idle shape of a `<task-notification>` (a `user` record); a mid-turn one is
  an `attachment` (146 of 308 tasks in this repo's transcripts), so half the
  batches would have read "open" and counted to the transcript's end. The
  hand-counted baseline beside it put E1 at 67 calls, its window running to
  the Monitor's expiry notice 30 min after the batch; under one rule it is
  21. Rule: a counter is tested on every record shape its event takes in real
  transcripts, and a baseline comes from the same function as what it is
  compared with.
- 2026-10-14 (B0): the first-step check was launched as `a && mkdir && (gpu) & (cpu) &`; `&`
  backgrounds the whole `&&` chain, so the CPU arm started before its directory existed, the log
  redirect failed and G2 never ran, unreported until the log was opened. Same session: STATE.md
  was edited by a Python script, against CLAUDE.md's Edit-tool rule. Rule: **create the output
  directory in its own command before launching parallel arms, and wait on each arm's exit.**
- 2026-10-21 (S1 unit 3), both again: `cd … && mkdir -p A B && … nohup … &` then the second arm's
  launch on the next line; the first `&` backgrounded the `mkdir` with it, and the second arm's log
  redirect failed. Caught at once (the shell printed the error), relaunched, nothing lost. The
  first edits to `status-S.md` were again a Python string replace. The rule lived only here, so a
  session that did not open this section repeated it. Rule unchanged; the `runner` template's
  launch line is the one to copy, with the `mkdir` as its own call.
- 2026-11-09 (C4 U1), a live run read as dead: A0 was launched as `setsid nohup python … &` and
  `$!` saved as its PID, but `setsid` forks, so `$!` was not the Python process. The wait loop's
  `kill -0` failed at once, the log was empty (stdout buffered during `torch.compile`), and the
  run was taken for reaped and relaunched into the same directory. The second process ran out of
  GPU memory at step 1 beside the first and wrote only a segment line to `train_log.jsonl`; no
  checkpoint or resume state was touched. Rule: **find a detached run's PID with `pgrep -f`, not
  `$!`, and launch it with `python -u`; before relaunching a run that looks dead, check
  `nvidia-smi` / `pgrep` for it.**
- 2026-10-21 (S1 unit 3), a comparison against the wrong null: `r3` scored step 0's compressions
  (the trained S on step 0's V_l) against the *trained* step's Haar draws, so its "outside" counts
  read 19–24 of 24 at every step from 512 and looked like a finding. Found reading the output
  (the trained step's own Haar range was [0, 0] there). Not re-run: the design used step 0 for its
  medians only, and those are right; the counts are marked "not read" (`status-S.md` "S1 unit 3").
  Rule: a summary that takes a null as an argument names whose null it is, and a test feeds it a
  mismatched pair.
- 2026-10-21 (S2 unit 1), three GPU out-of-memory stops in one unit, each the 2026-10-16 rule
  again: `wiring` held 8 feeds' logits and hidden states on the GPU (the probe's alone 0.6 GB);
  in `g0` the name `hook` kept the previous step's model alive into the next load; the preflight's
  G3 held step 128's weights and a copy of 8000's on the GPU beside the model. Each cost a run
  (the first two a runner round trip). Also: `write_b_eig` read `W_V` through
  `.double().cpu().numpy()`, which on a float64 tensor is the tensor itself, so writing `g W_V`
  changed the `W_V` the bias was then computed from; the float64 smoke test caught it, float32
  could not have. Rule: **a reference kept for a comparison goes to the CPU; a loop over steps
  `del`s every name that holds the model (hooks included); a numpy view of a weight that is about
  to be written is copied.**
- 2026-10-21 (S2 unit 1): S2's hook took the attention weights as `out[2]` (4.44's
  `(out, present, weights)`); 4.57 returns `(out, weights)`, and the smoke test failed there,
  found by running it under 4.57 before the PR as the rule below says (`PYTHONPATH` the
  `tf457` scratch). Fixed by taking the weights by shape. The records (4.44) are unchanged.
- 2026-10-14 (B0, `/challenge-pr` on #198): `core.nudge.Stack` called GPT-NeoX layers the
  4.44.2 way (the conda `mets` env, where the gate and the smoke test ran); the nightly installs
  4.57.6, where the call crashes and the obvious fix silently drops the causal mask. Rule: **code
  that calls a library's internals passes its smoke test in both environments (`mets` and
  `.venv`) before the PR, and states the contract it relies on (here: the mask is passed, never
  assumed).**
- 2026-10-16 (A2 unit 4): the launch script had an apostrophe inside `${VAR:?msg}` and failed
  `bash -n` before any stage ran (one runner round trip); the batch then ran out of GPU memory at
  step 64, nine steps in, because each record was held across prompts (resumed). STATE Blocked 58
  quoted the 64-node gate at 25 min; it took 90 (the G2 redraws scale with the nodes). STATE.md was
  again edited by a Python script (one line deleted), against the Edit-tool rule. Rule: **`bash -n`
  every launch script before handing it to the runner; a per-record GPU loop frees its record and
  empties the cache each iteration; a wall-time quote scales every stage the change touches.**
- 2026-10-28 (figure 12): `numbers.py` lists `repo:trackC_writeup/p_a5_push_record.json` (GitHub's
  events dating P-A5's registration, which GitHub keeps ~90 days) as a tracked record, but the
  deny-by-default `.gitignore` never whitelisted it: its only copy was untracked in `../Mets-work`,
  so `produce` refused in any other worktree, and removing that worktree would have lost it. CI did
  not see it because CI never runs `produce`. Rule: **a `repo:` record is checked with `git
  ls-files` when it is added; `git check-ignore -v` on any new non-`.py`/`.md` file before commit.**
- 2026-10-29, Track T T2 unit 1, a derivation that returned nonsense quietly: on `dodecahedron-67m`
  `c2_seeds.null_matched_tol` gave a centred tolerance of −3.05e-4, which counts energy rises as
  violations; only the gate failing on other grounds kept it out (3c's Parked 0 had already named
  the same function's zero-rate case). The env also met a transformers-5 checkpoint: its
  `tokenizer.json` did not load under tokenizers 0.19, and its config carries `head_dim` and
  `rope_parameters`, which 4.44 ignores. Rule: **a derived threshold refuses outside its meaning
  (τ ≤ 0, a quantile set by one unit); a model saved by a newer library is loaded with a check of
  each field the old one ignores and a known-trained test (loss), not trusted because it loads**
  (`trackT_timaeus/t2.py` `null_matched_tol`, `check_llama_config`, `convention`). A tracked doc
  (`status-T.md`'s card) was again edited by a Python script, against the Edit-tool rule.
- 2026-10-30, T5 U1b (`/challenge-pr` on #292, finding 1): the 2026-10-14 rule above (smoke test in
  both `mets` and `.venv` before the PR) was not followed. `t5b.py`'s parallel-residual forward
  returned 4.44's tuple, and the rotary smoke test called 4.44's `GPTNeoXRotaryEmbedding(dim, …)`;
  both crash under CI's 4.57, so the first nightly after merge would have gone red. The review
  caught it, not the author. The design's rotary gate row also lived only in a test, not in
  `gate()`. Fixed, re-run, numbers identical. `status-T.md` and `STATE.md` were again edited by
  Python scripts. Rule unchanged; **run `.venv/bin/python -m pytest <new>_smoke.py -m smoke` with
  `SMOKE_REAL_DEPS=1` before opening the PR, and a gate row the design names is a row of `gate()`.**
- 2026-11-01, C6 U1: the gate's known-answer row ("the re-inits' rates equal unit 3b's, else
  refuse") read its rates from the per-arm results. When rule 100 (a) found no plant-B dose,
  `gate_one` returned no arms, so the check compared two empty dicts and passed. That gate also
  wrote no B shares, so its refusal could not be told from a broken instrument. Found by reading
  `gate.json` after a 26 s refusal. Fixed before the re-gate (`412e53d8eca4`): the null rates are
  computed whatever the dose, the check refuses unless it covers every arm, and a refused step
  records its shares. The result was unchanged. **A known-answer check asserts that it compared
  something (the key set it was meant to cover). A refusal records the numbers it refused on.**
  In the same unit, an Edit to this file failed (not yet read) and the commit went out without
  it; caught at `git status`.
- 2026-11-05, T5 U4b (`/challenge-pr` on #311, finding 1): `t5h.RESUMABLE`, written to let A0's
  state cross *one* named code change, was keyed on the old code alone, so that state would resume
  under any later `t5h`. The guard would have passed silently, with only a `from_code` field in the
  log to show it, and its test asserted the over-broad case (`resume_allowed(old, "new")`). Nothing
  had resumed through it yet. Fixed: crossings are (from, to) pairs in a sidecar outside the hash,
  since a pair names the code that reads it. **An exception to a guard names both ends, and its
  test asserts that a third value is refused.**
- 2026-11-15, C4′ U1 (`/challenge-pr` on #351, findings 1 and 4): `c4p_read.read` stored the run's
  date for the loss beside from `date_on(v, "step")`, step's window, whatever schedule the label
  named. A run reading "consistent with cumulative" with its rise at 4000 is unreadable on that
  window, so the date was `None`, and `loss` skipped `None` with `continue`: the loss at the date
  would have been silently absent. The registration guard also checked only the entry's id, not
  the code it named. Nothing had read the run yet. Fixed (`f5b158635210`): a date per schedule on
  its own window, `loss` refuses on no date, and the guard requires the entry and the gate to name
  this code. **A value "beside" a label is computed on the same window as the label. A `continue`
  on a missing input is a refusal written as a skip.**

**The rule now.** Refuse rather than degrade (standing rule 4). Before
launching a batch, inspect the **first** output for populated content, not
just existence. Status: 📋 `CLAUDE.md`; ⚠️ no automatic run-directory
validator yet — candidate tool: `tools/verify_run_dir.py`. 2026-12-02: checked whether any
shared writer refuses at write time: none (193 modules call `json.dump` directly, 1 outside
`core/artifacts.py` calls `validate_artifact`; the command is in `core/records.py`). ✅ for new
code: `core/records.write_record` refuses a missing (`None`), empty, non-finite or constant
required value, per child with `require_each`, and writes its counts as `_populated`.
⚠️ Existing runners are not migrated (their code hashes are pinned by registered instruments);
the next runner written uses it, ✅ enforced by `tools/lint_repo.py` rule 11 (`json-writer`; the
direct writers frozen, with their write counts, in `tools/json_writers_allowlist.cfg`, which may
only shrink; a non-record write is marked `# json-writer: <reason>` on its line). 2026-12-02,
`/challenge-pr` on #421: the first version missed `.write(json.dumps(` (the JSONL logs; 9 trackC
runners and `core/train_guard.py`, written the same day as the writer, got through), crashed on
a call split over lines, and passed any file that *mentioned* `core.records`. Its tests covered
the forms the regex already knew, not the claim "a module that writes JSON": test the claim.

- 2026-12-05, B7′ (c) and (c′) (`b7pc_types.py`, `b7pcp_position.py`): `write_record` refused the
  read twice in one session, each time after the full computation, because the required paths
  were string summaries (and nullable readings). Both times the output was printed only in the
  traceback or not at all, and the fix changed the code hash, so the gate was re-run. Rule:
  **a new runner's `require=` names numeric counts (rows, kept, separable per step), chosen
  when the record's shape is written, before the first run**.

- 2026-12-07, C8′ (s1′b) (`c8ps1b.py`): a wrapper added a partition "P" to (s1)'s code by patching
  `spec` and `PARTITIONS`, but (s1)'s `builder_check` loops over its own literal `("L", "M", "b")`,
  so the record's check 1 covered L and M (and "b", not run) and never P; the record says "pass".
  Found reading the record's `checks`, after the run; P's builder was run by hand (passes). Rule:
  **a wrapper that extends what the wrapped code iterates over greps the wrapped file for every
  literal of the old set, and its test asserts the record's checks name each new member.**
- 2026-12-07, C8′ (s2⁗) (`c8ps2q.py`): the same session, the rule above (2026-12-05) broken again:
  `require=` named "pairs", a mapping of strings, and the read was refused after 58 GPU-min of probes
  (the probes were kept; the read is seconds). The tests called `read_body`, never `main`. Rule as
  above, plus: **a new runner's test calls `main` end to end on planted input**, which is where
  `write_record` runs.
- 2026-12-17, X19′ (`x19p_pc.py`, `x19p_nn.py`): the same rule broken a third time, twice in one
  session: both reads named `require=(("reading",),)`, a text label, and `x19p_pc`'s read was refused
  after its plant's bisection (≈ 10 CPU-min); the fix changed the code hash, so both gates were re-run.
  X19a (12-16) had hit it too. The tests covered the statistics, not `read`. Prose rules have not held
  three times, so the next step is mechanical: **`tools/lint_repo.py` rule 12, `require-text-key`**
  (built the same day, #486): a `write_record` call whose `require=` key the function sets, on the record it
  writes, to a string, an f-string, a `-> str` call or another record's text field is a tier-0 error, before any
  run. It finds both X19′ readers as first pushed, and nothing else in the repo.
- 2026-12-11, S4′ U2 (`trackS_subspace/status-S.md` "Tu4 plain s2: `read` refused"): one of three
  parallel `cells` parts died of CUDA out-of-memory beside the trainer. The queue script never checked
  the parts' exit codes, and `read` refused loudly in the log at 10:36. But the session's watcher
  waited only for `reading.json`, the success artifact, so it never fired. The session sat idle
  from 09:20 to 13:05 (the user's 6-hour window ended at 11:00) until the user asked. Rule:
  **a watcher waits for the step to end (its log's next marker or the process exiting), not for its
  success file, and a background timer runs beside it as a fallback; a queue that runs parts in
  parallel checks each part's exit code before the step that needs them all.**
- 2026-12-16, X19g (CodeRabbit on #485): the reader took a record as good when it had no `stopped` and had `done`,
  but U3's runner records a failed known answer without `stopped` and X19g's own runner kept going past one (54000's
  wiring 1.3e-4 against U3's 1e-4) and wrote `done`. Here the design had said "wiring recorded, not gated", so the
  reading stood (re-read, unchanged), but nothing in the reader would have caught a failed (iii) or (v) either. The
  same review found three other readers (X19a, X19b, X19f) that accepted a passed gate without checking it was
  computed on the inputs being read. Rule: **a reader re-derives "is this record usable" from the producer's own
  refusal function, not from the flag the writer happened to set; and a gate names the input digests it ran on,
  which the read compares.** Also this session: `cd513f72` was committed without `./scripts/check.sh` (a lit scan
  left `docs/lit_ledger.md` stale; fixed in the next commit): `check.sh && git commit` is the only commit form.
- 2026-12-17 (#486, CodeRabbit round 1): to insert a test, Claude replaced the text from a function header to the next
  `\n\n\ndef ` with a script. The span also held the tail of the previous test (its `pytest.raises` refusal case), so the
  refusal case was deleted and the suite stayed green. CodeRabbit's round 2 caught it. Rule: **an edit by span (from A
  to the next B) is checked with `git diff` for lines removed outside the intended block before committing; prefer an
  anchored insert after a unique line.**
- 2026-12-18 (X19a‴): two refusals that worked and still cost time. (1) The new reader pointed its known answer at
  `x19p_pc.OUT` (the module default, `pc`), which `status-C.md` says is refused; the record of record is `pc3`. A smoke
  run before any output hit the refusal (`meas` missing). (2) The gate's writer recorded the null arm's λ as `None` (by
  design it has none), and `write_record` refused the whole gate after ≈ 10 CPU-min of correct output; the writer was
  changed and the gate re-run. Rules: **a new reader of another unit's records takes their path from that unit's
  "records of record" line, not from the module's default; a value that is absent by design (its own recorded label
  says why, e.g. "not targeted" has no λ) is omitted rather than written `None`; any other missing value stays `None`,
  so the writer's guard still refuses it** (narrowed after `/challenge-pr` on #488 round 4, finding 4).
- 2026-12-20 (C8′ (c) spectrum, stand-in review on #491): `c8p_c_spec.py` defined `KNOWN_TOL = 5e-3` for its known
  answer (top Ritz value = the published tops) and never compared against it; 4 of 21 cells exceeded it (up to 1.7 %),
  and the write-up explained the gap, but the code would have written a wrong operator's records just as quietly.
  The gaps were all upward (a better-converged top), so the records stand. Rule: **a constant named for a known
  answer is used in a refusal or does not exist; "reported, not gated" is stated in the docstring and the record.**
  Scope (after `/challenge-pr` on #492, finding 1): code written from 2026-12-20 on. `c8p_c_spec.py` predates it and
  keeps the constant, because an edit stales its records' `code` hash; its "reported, not gated" is stated in
  `status-C.md` "C8′ (c) on one page", caveat (i). The user may prefer the edit and a re-stamped hash instead.
- 2026-12-20 (stand-in `/code-review` of #488, two days after its results were read): `s4p_u3c.cmd_read` checked the
  plants' code hash but not their verdict, and `x21g.read` did not require `done`. Both records were fine (plants
  passed; every step `done`), so nothing changed, but the 2026-12-16 rule above was written before #488 and not applied
  to it. Cause: #488 was over CodeRabbit's 100 files, and its `/challenge-pr` rounds read intent, not lines. Rule: **a
  PR CodeRabbit skips gets a line-level stand-in before its results are written up, not after.**
- 2026-12-23 (C8′ (d)'s close): K3 ran at launch, the reader and trainer were then amended (state 2048, a readout),
  and `records` accepted the old `k3.json` because it checks `pass`, not `code`. Nothing moved (the diff leaves
  `k3()` alone; re-run under the final code: identical). Rule: a gate record is accepted only with its producer's
  current code hash, or re-run after an amendment. The same for cached outputs: `c8pd records` reuses head scores and
  record files without checking their code (stand-in review on #494; this run wrote them all in one pass).
- 2026-12-27 (`/code-review` on #495): two readers were frozen without ever being run. `x13w read` named `labels`, a dict
  of words, in `require=`, so it could not write at all; `x19d_subst read` crashed on the lost-arm cases its rule
  exists to handle. `require-text-key` missed the first because the dict was filled after it was made. **Code: the lint
  now follows `rec[key][...] = text`** (it flags the old `x13w.py`). No lint sees the second: **a reader is run on a
  synthetic record, each lost or dropped case included, before its rule freezes** (both now have that test).
- 2026-12-28 (X22 B1): **a check that read one shape of the mistake.** `x22_swap read` required two keys that hold
  words, and `write_record` refused after three seeds' run. Lint `require-text-key` existed and passed it: the values
  were a dict comprehension over a dict filled with words, a conditional on one side. The rule now follows both
  (`tools/lint_repo.py`, a test with that shape). The read's write moved to `x22_swap_read.py`, because an edit to
  `x22_swap.py` would have staled its own records (they hash it).

## 3. The input changes underneath code that assumed it was fixed

**Instances.**
- 2026-12-24, C1's GPT-2 Large count: the run loaded its second model only after finishing the first. `pythia-410m`'s `main` has no weights on disk (the step revisions do), so it failed about 12 minutes in and the whole run was repeated. It had no gate stage, against CLAUDE.md's "gate stage first". Before a loop over models or checkpoints, open every one of them; a launch's first stage can do only that.
- 2026-12-03, figure 13 (Blocked 116): `numbers produce` refused on `repo:core/evalues.py`,
  changed by #438 after the table was last written. No check had flagged it, because CI's `numbers
  check` reads the table, not the records' hashes. Separately, the main tree's `.venv`, which wrote
  `numbers.json` on 12-02, is now Python 3.15 without matplotlib, so the figures were drawn under
  conda `mets`, and one unrelated PDF (`fig12_ridge`) moved in its last digits and was restored.
  Also, the 10-29 write-up's "every negative cell stays negative" under the size correction was
  wrong: 46 near-zero cells flip. Cost: minutes; no number in the paper moved. Rule: **a PR that
  edits a file listed in `numbers.RECORDS` runs `numbers produce` (with `--reread`) in the same
  PR**, and **a figure is redrawn only with the interpreter its PDFs were drawn with, keeping only
  the figure meant to change.**
- 2026-11-24, C4′ (d)+(f) U3b: the batch script assumed the environment of earlier runs. It set
  `HF_HUB_OFFLINE=1` without `HF_HOME` (the cache is on `HDD_1TB/mets_data/hf`, as `c4_train`'s
  docstring says), so the first launch died loading `pythia-70m`; and it ran two 70m trainings
  side by side on the 10 GB 3080, where A0's run died of CUDA OOM (n_micro 512 leaves too little
  for two). The `runner` agent fixed both without touching the numerics (sequential pairs; the
  OOM'd segment logged no update); cost ≈ 1 h of wall time. Rule: **a batch copies the export
  line of the last batch that ran** (`HDD_1TB/mets_data/c4pdf/u3b_batch.sh` now has it), and
  **two trainings never share the 3080**; forward-pass work (records, heads) can.
- 2026-12-20, C8′ (c) top-12 spectrum: launched on the user's request while `s3i_queue.sh` was waiting for
  the s3w queue to free the GPU. The queue's guard polls only named queue scripts, so it started C8′ (s3i)'s
  `train I256` a minute later beside the Lanczos job (6.5 GB of HVP state) and died of CUDA OOM at its first
  step (08:45). Relaunched after the job exited (partial run moved to `I256.oom-0845`); cost ≈ 1.5 h of the
  queue. Rule: **before a GPU job, read STATE's Active row and `ls -t Mets_hdd_storage/*/*queue*.log`
  for a queue waiting on the GPU; a backward pass (HVP, Lanczos) counts as training here.**
- 2026-12-20, C8′ (s3x): a known-answer check (g over two micro-batch splits) used an 8-row split at 1024
  context without sizing it; the fp32 logits alone are 8 × 1024 × 50304 × 4 B = 1.6 GB, and it died of CUDA
  OOM before any record (16:20). The split became 2 rows (`8a75a054`); cost ≈ 5 min. Rule: **a check's batch
  is sized like the measurement's (rows × ctx × vocab × 4 B for the logits) before launch, not guessed.**
- 2026-10-23, C5 unit 1: `c5_massive.code_sha()` hashed the source files each time it was
  called, and pass 1 (a 27-minute run) stamped each record with it. Freezing τ_p and adding a
  `--seeds` flag mid-run changed the file, so the running process, still executing the code it
  loaded, labelled its later records with newer hashes (180 files under three hashes).
  `select`'s one-code check refused it, so no output was wrong; cost: the pass re-run under one
  hash (the first set aside as `2026-10-23-u1-v0`). Every earlier `code_sha` in the repo has the
  same shape (`c2_seeds`, `c2_aniso`, `a5_seeds`). Rule: **a run's code hash is taken once, when
  the process starts** (`functools.lru_cache`), and nothing the run imports is edited while it runs.
- 2026-10-20, `P-A5`'s registration: the first entry from a track directory. A5 unit 1 had
  taught `check_registry` the phase value `A` and written "accepted" in STATE, but two other
  readers of the registry still assumed every phase lives in `p<N>_*`: `check_registry`'s ID
  allowlist (`P-A5`'s mentions in the tree were invisible to the coverage check) and
  `render_experiments._phases_on_disk` (a test failed: phase `A` "has no directory"; once fixed,
  `trackB_circuit/` showed as an unexplained phase). Found by reading the allowlist and by
  running `check.sh` on the registration branch, both before any PR; no seed was affected. Rule: **a new value in a registry field is
  checked by every reader of that field** (`grep -rn '"phase"\|\["phase"\]' tools/`), not only the
  one that rejected it first.
- 2026-10-17, A2 unit 5: the per-component pass ran out of GPU memory on the 2,041-token
  passages twice; the second time because the shared loader sets `output_attentions=True`, so
  all 24 layers' (16, n, n) maps stayed alive through a pass that never read them (v1's n ≈ 511
  hid it). Rule: **a reader that moves to longer inputs passes the loader's memory-heavy flags
  explicitly** (here `output_attentions=False`) instead of inheriting them.
- 2026-10-09, Phase 10 E1: the rule borrowed 1e's `u2_attn.check_pass` for a pass read at
  blocks 0–23, but that check was written for 1e's blocks 0–22: it compares `x + attn + mlp`
  with the next stored hidden state, and `hs[24]` is after `final_layer_norm` (1e had refused
  block 23 for exactly this). The first record refused (off by 0.1), ~1 min lost; block 23 is
  now checked through the final norm, written into the rule as a departure before any reading.
  Rule: a borrowed check's range is part of its input; when the new reader's range is wider,
  read the check before writing "the check above" into a rule.
- 2026-10-09, Phase 10 R9 / R2: #166 added c3x's learned split to `p10_label_source.SPLITS`, but
  F1's, F12's and A0's readers checked a split column's steps against the older `LEARNED_SPLIT`
  (c3's two only), so `c3x_learned` would have been asked for all 18 steps and refused. Found by
  reading the step check before launching (no run lost); fixed to `SPLITS` with a test. Rule: a
  list of columns lives in one constant; a second, narrower tuple of the same thing is a stale copy.
- 2026-10-07, 1e U2's per-head arm: the rule's populated check (every cell finite on ≥ 90 % of
  targets) assumed every head reads some key besides key 0 and the token itself. Trained heads
  do not: at 143000 L18 head 3 puts all its weight on key 0 at 1,817 of 1,839 targets, and
  other heads attend only to the token itself, so the head's keys part or `V = I` field is 0
  there. The check refused three times on the first cell (~4 min); the rule was amended before
  any reading to accept exactly those gaps, verified per head (≥ 0.9999 on key 0 and the token
  itself), and still refuse any other, but only on the first run: the report then dropped every
  short cell on the other 269 without checking why, and `/challenge-pr` on #161 found 2 the
  explanation does not cover (v1's L18 head 3 at 143000 on a newline, a second sink). The report
  now checks every record and names them. Also: the CPU ascent step ran 12 workers each with
  multi-threaded BLAS (load 34) and crawled until restarted with `OMP_NUM_THREADS=1`, and a
  `pgrep -f "<cmd>" | xargs kill` in the same shell line killed its own restart. Rule: a check
  that "every unit is populated" names why a unit may legitimately be empty; a process pool
  pins BLAS to one thread; never `pgrep -f` a pattern the killing command line contains; a
  check the rule names for the first cell is run again wherever its outcome is used.
- 2026-10-07, 1e U2's attention arm: the first check ran on the rule's first cell
  (`wiki_paragraph_long`, 1,840 tokens) in a fresh process, and the batch died twice on the
  next runs with CUDA out of memory: the hooks held the previous checkpoint's model, and the
  captured key-0 column `w[..., 0]` was a view that kept every layer's (16, n, n) attention map
  alive (6.4 GB at 2,041 tokens, 5.2 GB at 1,840, which just fit). Cost: two relaunches, ~5 min,
  no record kept from the failed runs. Rule: a first check that also gates memory runs on the
  **largest** input and on a **second** pass in the same process, and a captured slice of a
  big tensor is cloned.
- 2026-10-06, the `φ_β` probe (#155, `tools/run/p10_phi_wells_probe.py`): it applied the
  measured β = 3.5 to raw and cloud-centred unit rows, but β was fitted on unit LN1 rows
  (`status-1d.md` "β refit"), and its "2–4 wells" went into a merged handoff line. Found
  while writing 1e's design, before anything was read on it; the number is marked as off-frame
  and not used (`design-1e.md` "Inputs, fixed here"). Rule: a measured parameter carries the
  frame it was measured in, and a reader that takes it reads in that frame or says it does not.
- 2026-10-05, Phase 10 R1: the batch driver set `OMP_NUM_THREADS=1` to run 14 readers in
  parallel. §1.9's and §1.10's readers rank float32 Gram entries, and copies tie exactly at
  layer 0, so the thread count (an environment setting, not an input anyone recorded) moved
  one record's kNN control by 0.27 and the c0 column stopped reproducing the published
  records. The c0 reproduction check caught it before anything was read; one 32-min re-run at
  the default threads. No reading label changed. Rule: a result that ranks float32 values is
  reproduced at the thread count it was made at, and a driver does not change BLAS threads
  without checking a reproduction first (`handoff-10.md` Parked: float64 Grams).
- 2026-10-05, 1d unit 4: two runners built for the 7 v1 prompts (512 tokens)
  were pointed at three short designed prompts (90–199 kept tokens). Unit 2's
  guard against a NaN group bar (#132) raised for the **whole run** when three
  raw / size-4 cells, a beside arm, had re-init groups their Gaussians never
  form (`s` = ∞): a refusal scoped wider than the defect. Now the cell refuses
  alone, listed. The same parametrisation renamed a variable to `keys` inside
  `scale_real diagnose`, which has its own `keys` (condition names), so the
  loop iterated over condition names (`KeyError: 'window'`); no test runs that
  command. Both found by the run, after the records, before any result was
  read; ~5 min lost. Rule: a guard's scope is the cell it protects, and a
  mechanical rename gets a grep for the new name in each function it enters.
- 2026-09-23, #69: the PR said "2661 passed"; CI said 1 failed, and `main`
  went red on merge (no branch protection, lesson 5). The gate ran before
  `git add`, so `tools/rewrite_moved_refs.py` was untracked and its new test
  (which reads `git ls-files`) never saw it; its docstring matched its own
  rule. The lint, meanwhile, walked the filesystem. Rule: run the gate after
  `git add`, and a check reads the tracked set, as CI does. Found by
  `/challenge-pr`, not by the author.
- 2026-09-22: battery v2 (8 → 20 metastability prompts) landed 2026-09-19.
  `p7_motifs/p_i5_ablation.py` iterates whatever `core.config.PROMPTS` holds,
  and its calibration record stores no battery hash — so the **registered**
  P-I5 gate now silently runs on 20 prompts, not the 8 it was calibrated on.
  The nightly smoke test caught it (`assert 20 == 8`) and has been red for
  four nights with nobody noticing. 14 live files iterate the live battery.
- `6de78d0`: a cache asserted by identity, which scipy 1.18 showed it never did.
- `0ef60d0`: transformers 5 broke the smoke tier; pinned `<5`.
- 2026-10-29: pytest 9.2.0 (released between 10-26 and 10-29) broke mutmut 3.8.0's harness
  (`Item._nodeid` gone); the mutation tier went red on #285, which only touched `pyproject.toml`.
  mutmut was pinned exactly, but pytest was not; it is now pinned in `requirements/mutation.txt`.
- 2026-09-29, the audit: `run_7.py` (Phase 7's producer, read by four
  registered rows) rebuilt pair positions from the live text and recorded a
  key list as its "battery hash". A text edited under an unchanged key would
  have moved every pair with nothing failing. Latent (no text has changed);
  `status-7.md` finding 9. The input can change by *growing* or by an
  *edited text*; P-I5's pin only covered the first. `/challenge-pr` then
  found the audit's own blind spots: the degeneracy gate still judged the
  full text while the pairs read the run's prefix, and a grep for
  `PROMPTS` cannot see code that stamps the live hash without reading the
  battery (`p2b_io.py`) or that edits `PROMPTS` after hashing it
  (`run_1 --length-sweep`). An audit by grep covers only what it greps for.
- 2026-10-02, 1d unit 2 trained cells: `arch_null run` wrote `token_sets.json`
  into `<out>/<step>/` without creating it; in the first check, `norms` had
  always made that directory first. A new `--out` crashed the batch at launch
  (cost: one relaunch and a fix commit, `cddcba7`). A stage that writes
  makes its own directory; no test ran `run` on a fresh `--out`.
- 2026-10-15, A1a's batch (Track A unit 4): `a1a.ln_from` read `model.gpt_neox.layers`, but
  `core.models.load_model` returns the bare `GPTNeoXModel`; the gate's LN cache loads the LM
  (`b0_gate.load`), so the gate never touched the batch's loader. The batch crashed on its first
  load, before any record (cost: one gate re-run, 6 min, since the fix changed the code hash the
  gate checks). `Hooked` already had `getattr(model, "gpt_neox", model)`. Two loaders return two
  shapes. A batch whose gate is tied to its code hash cannot run before its gate, so whatever the
  batch takes from the model gets a test on the object `load_model` actually returns.
- 2026-11-01, C6 close-out: `trackC_writeup/numbers.json` hashes `claims/registry.json` as one
  of its records, but CLAIM-C's withdrawal (#296) changed the registry without re-running
  `produce`, so the tracked table hashed a registry that no longer existed, and CI passed (`check`
  renders from the table and never re-hashes the records). `produce` refused at the next change
  (the refusal worked; cost: one check that no `reg.*` key moved). A PR that edits a `repo:`
  record of `numbers.py` re-runs `produce` in the same PR; CI now recomputes every key from the
  `repo:` records and fails if a value moved (`test_keys_from_tracked_records_match_the_table`).
  Again 2026-11-14 (C4 close-out): `P-SCH1`'s registration (`6ceacb1`, the user's commit from
  `design-C4.md` "The draft entry") changed the registry without `produce`; the refusal worked
  and no key moved. The draft entry's instructions did not name the step. A drafted registry
  entry lists `numbers produce --reread repo:claims/registry.json` beside the commit it asks for.
- 2026-11-09, S4 U2: the design took C2's 512-Pythia-token cut as safe for the toys because the 7 v1
  prompts retokenize to 503–842 toy tokens. On the library's `val`, 4 of 64 items retokenize to
  1028–1299, past the toys' 1024-position context. The first run stopped on a shape error, so
  nothing was read wrong (cost: one rerun). Those items are now set beside, like the ¼ bar, and not
  cut. A range measured on one prompt set is not a bound on another.
- 2026-11-17, C4′ U2: the design addendum, written before output, merged "bit-equal" consecutive
  A0 states, because A0's first update runs at lr 0. A0₀ and A0₁ are equal in value but differ in
  19 signed zeros, so their byte hashes differ. A four-model smoke test in scratch caught it
  before any job's K (cost: one commit). Values are now compared, with −0 = +0. "Unchanged" means
  equal values, not equal bytes.
- 2026-11-26, C9 U2b: D7 (a)'s snapped arm took "the planted step" to be the step after the gap
  (`i + 1`), as it is for A3's dip on Pythia's one-octave gaps. A3's fixed 0.25-octave dip on the
  harness arms' finer grid has its noise-free minimum a step or more later (48–64 → 80), so E6
  read 0.000 on the first gate pass. Noticed because 0.000 is not a power reading. The first pass
  was set aside (`gate-v0`). The arm now locates the noise-free plant and snaps that
  (`test_planted_step_is_where_the_noise_free_plant_is_located`), and a half plant refuses if it
  is not at `i + 1`. Cost: one re-gate, 36 min CPU. Same unit: the design said GPT-2's E10
  interval (50, 100] "snaps to 32 either way". Tag 60 is 15 Pythia steps, so it snaps to 16 or 32
  (beside only; no reading). A construction placed on one grid is re-derived on the next grid,
  not carried over.

**The rule now.** Anything whose result is recorded names the exact input
set it ran on (a hash of the texts, not a key list) and refuses on a
mismatch. Code that rebuilds positions from the live text also checks them
against the run's `tokens.txt` (`core.battery_structure.verified_prompt_ids`).
Status per file: `docs/battery_consumers.md` (audit 2026-09-29; P-I5 and
`run_7.py` fixed, `CLAIM-C`'s growth is the user's call, three tier-1 files
not fixed).

- 2026-12-13, CodeRabbit on #482 (Library L′ (a)): `known.json` was accepted when its `code` matched the records' (the pattern's rule, applied
  to code only): it named no `k`, no library hash, no span identity, and `code_sha()` hashed no prompt texts, so a known answer on 8 items could
  stand for 1024 and a changed `hdbscan_code` would not have changed any hash. My own read of the gate and `/challenge-pr` rounds 1–7 did
  not see it. Fixed before the result was cited: the gate compares `code`, `k`, `library_hash`, `span_sha` and T5 U2's `prompts_hash`
  (`tests/test_l2p.py`), and the whole run was repeated on the corrected code (`2026-12-13-r2`) and compared with the first. **A gate names every
  input its answer depends on, not just the code; "what would have to change for this known answer to be about other data?" is the question.**
- 2026-12-15, C10 X5b: the smoke test ran W1's float64 pass on the CPU (W1 1.5e-12) and the queue ran it on the 3080, where 410m in
  float64 with `output_attentions=True` and float64 logits ran out of memory 13 s in (7.96 GiB held, 1.15 GiB more asked). The queue
  stopped at its first failure, so U4 did not start either; it sat idle ≈ 45 min until the session looked. Nothing was written
  (the record is saved only after W1). Fixed by running W1–W2 on the CPU, the smoke test's own device (`30f4347f`; float64 on either
  device, the 1e-9 test unchanged). Rule (the 2026-10-07 rule's sibling): **a smoke test runs on the device and dtype of the run it
  stands for, or the design says which path it did not cover**; a float64 forward pass of 410m with attentions does not fit the 3080.
  The same evening U4 finished step 1000 (18 min) and died loading 4000: the loop freed `model` but the hook, the pass and the base
  cores still held it (`bdc02b3e`; the 2026-10-07 instance again). The smoke test ran one step. **A multi-step runner's smoke test
  runs two steps in one process.**
- 2026-12-16, X19g: the rule above was not followed. X19g reused U3's `_Pass` without a smoke test; step 8000 finished and 16000
  ran out of GPU memory at its first pass, because the loop deleted `model` but the previous `_Pass` still held its base hidden
  states (`7ef46ca0`; the third instance). Cost ≈ 3 min, nothing lost. The same morning two further mechanics: (i) editing
  `x19a.py` while its pass ran: `code_sha()` re-reads the file for every record, so the next record would have carried a new code
  and the reader would have refused the mixed set; reverted within a minute (all 36 records share `c5fab6281e0c`). **A runner that
  hashes its own source per record freezes that file until it exits; queue reader fixes for after.** (ii) X19b's seeds 1 and 4
  exist only in the HDD cache (`HF_HOME`), which C5 M1u's `plan.json` records; the pass failed loudly at the first load.
- 2026-12-17 (#486, CodeRabbit rounds 1–3): records were bound to **names**, not **contents**, four ways. A checkpoint by
  path (X19a's gate compared E2, which a LayerNorm or an O R, R⁻¹ V rescaling leaves equal); a prompt by key and pair
  positions (an edit keeping the pairs passed); measurement code by source but not its constants (N_TOK, N_HEADS); and
  a step file skipped as "done" without its fingerprint. Each fix bound the bytes (checkpoint sha256, token ids'
  sha256, a fingerprint over code and configuration) and was re-run; no value moved. Rule: **a record names what it
  was computed from by content digest (weights, token ids, configuration), and every reuse (resume, gate, read)
  checks the digest, not the name.**

- 2026-12-18 (X20g, S4′ U3b): **I started a second GPU job beside one whose peak I knew.** X20g's S2 pass at step 4000
  needs ≈ 7.9 GB of the 3080's 10 (X20d hit the same wall on 12-15); S4′ U3b's toy gate took 1.9 GB, and X20g died of
  CUDA out of memory at its step 4000's first arm. Nothing was lost (S2's pass resumes per step) and the resume re-ran
  under the same code. Rule: **before a second GPU job, read `nvidia-smi` against the first one's known peak; S2-pass
  jobs (C10 U3/U4, X20d, X20g) run alone on the card.**

## 4. Tests that assert a property of the machine, not of the code

- 2026-12-24: `test_session_state_hook` expected `origin/main`'s STATE over a branch's, which held only while both
  commits landed in one second; under a GPU job's load they did not. A test of "which is newer" sets both dates.

**Instances.**
- 2026-12-24 (`tools/ts_weights.py`, `tools/ts_e0_backward.py`): both found the main tree with `git rev-parse
  --git-common-dir`, which answers with a path relative to the script's folder, and resolved it against the process's
  folder: run from the repo root, as their docstrings say, they looked for `WDS_500/data`. It crashed (no wrong
  output). Fixed with `--path-format=absolute`. Rule: **a path a tool resolves is resolved against the file, not the
  caller's folder.**
- 2026-12-23 (`tests/test_x19d_train.py`, first version): the tests built a "tiny NeoX" from `transformers`, which
  `tests/conftest.py` replaces with a stub. One test passed by looping over no layers; two others failed, which is how
  it showed. Rule: **a torch test builds its model from plain tensors (or is a `smoke` test), and a loop over a
  model's parts asserts how many it saw.**
- 2026-11-23, C4′ (d)+(f) U1 (H-d): the design asked F¹, a re-run of C4's flat arm on the same
  harness, to equal F bit for bit, on the strength of "the first re-trained step's loss
  reproduced to every digit" (C4′ (c) U2). That was a one-update check. F¹'s update-1 loss does
  equal F's, but its weights differ at update 4, the first state compared (max |Δ| 0.0017), and the
  gap grows (0.067 at 128); the cause was not tested, and an earlier status entry had already
  recorded non-deterministic kernels. One hour of GPU was spent on a run whose
  stated check could not pass; it still serves as the reference, as a near-replicate. In the same
  unit H-d's code listed F's states 1 and 2, which F¹'s grid never saves; the runner caught it
  before any output was misread. Rule: **"reproducible" is measured at the horizon a design needs
  (several updates and a saved state), not inferred from one update's loss; a check's step list is
  built from the states both runs actually save**.
- 2026-11-26, C9 U2a: the known answer asked the new weights producer to equal `a3_weights`' E7
  and E8 exactly (`== 0`), on the reasoning that it was the same code on the same float32 load.
  The first 410m record differed by 1e-13 relative in α: 8 processes at 2 BLAS threads each,
  against A3's one at the default. Caught on the first record, before the known answer ran, and
  changed to relative 1e-9 (`fe1bd4c`). Rule: **a reproduction across runs compares at a stated
  tolerance; "the same code" does not mean the same bits once the thread count changes.**
- 2026-11-09 (#337's push run red, its PR run green on the same commit):
  `test_rows_ngram_reads_and_refuses` named three scratch dirs `hash(str(kw)) % 1000`; `str`
  hashes are salted per process, so about 1 run in 330 two names collided and `mkdir`
  raised. Fixed: the dirs are named by index. Rule: **nothing a test builds (paths, seeds,
  data) comes from `hash()` of a str/bytes**; use an index or `zlib.crc32`. Not fixed, parked
  (`/challenge-pr` on #338, finding 3): `tests/test_phase2b_io.py` and `test_phase2b_runner.py`
  seed fixture data from `abs(hash(stem))`, so their inputs differ run to run; no failure
  seen; cost, four lines; it changes no decision, only whether those tests are reproducible.
- 2026-10-16, B2a unit 1 (#208, blocked a merge): `test_b2a` asserted a planted plane's angle
  < 1e-10 through `plane_angle`, an arccos of the smallest singular value, which near 0 resolves
  only to √(2 eps) ≈ 1.5e-8. The same commit passed on the PR run and failed on the push run at
  1.49e-8 (BLAS rounding). Fixed by asserting sin of the angle, `‖U − PPᵀU‖₂`, exact to rounding
  (`e947a04`). Rule: **a tolerance below an instrument's resolution tests the machine**; check the
  resolution of the formula (arccos, sqrt near 0) before choosing the bound.
- 2026-10-06, Phase 10 R7: check (d) compared a 2-token pass with the passage's 512-token pass
  at 1e-5, a tolerance borrowed from re-running the *same* input against Stage 0. At step 143000
  float32 sequence-length noise is 1.5e-5 even unbatched, so the gate refused `latex_monograph`
  (1.06e-5). Caught at the gate, fixed as a departure (1e-4, `design-10.md` "R7"). Rule: a
  numeric tolerance is placed for one computation; reusing it for another (different shape,
  length, batch or device) needs that computation's noise measured first, at the latest checkpoint.
- 2026-09-22: two float32 tests compared roundoff at d=128 (itself ~1e-06)
  with a 1e-06 tolerance. Pass/fail was decided by the runner's CPU kernel;
  `main` was red from #57 to #60, and then went *green* on `086bdd1` without
  a fix. Fixed in #61 by testing at d=1024, where the margin is ≥ 3.3×.
- `238b503`: tier 0 went red because a module imported numpy at scope — passed
  on every dev machine, all of which have numpy.
- CI ran Python 3.11; the local envs are 3.14 (`.venv`) and 3.10 (conda). Fixed
  by #63 (matrix py3.10 + py3.14).
- 2026-09-24: `tests/conftest.py` replaces `core.config` with a stub whose
  `PROMPTS` has 2 keys, so a test that imports `PROMPTS` checks the stub, not the
  battery. `test_holdout.py` failed on that and now reads the keys from
  `core/config.py` with `ast`. Any test asserting on the real battery has to do the same.
- 2026-09-27: on the fleet box (aarch64, OpenBLAS `neoversen1`, py3.10) the
  gate has 4 failures that CI's x86 py3.10 passes: an eigenvalue count at
  `1e-10` (7 vs 6, `test_phase2b_schur.py`), an energy fraction on an exact
  tie (1.0 vs 0.0, `test_phase2b_head_circuits.py`), a corrected R² 0.18 vs
  < 0.05 (`test_p10_partition_function.py`), and a refusal whose branch
  (ties vs draws) flips (`test_p_i1_attainable_floor.py`). CI has no ARM leg.
- 2026-10-07: #160 and #161 were red in CI's deps tier from their first push.
  `tests/test_p1e_u2_attn.py` and `test_p1e_u2_heads.py` build a tiny real
  GPT-NeoX, marked `deps`. Outside `SMOKE_REAL_DEPS=1`, `conftest.py` makes transformers a
  MagicMock, so the model had no layers ("stack expects a non-empty TensorList";
  the parallel-residual refusal never raised). They had passed only with real
  transformers 4.44 on the box. Under CI's 4.57 the hooks broke as well:
  `GPTNeoXAttention._attn` no longer exists (it became the module-level
  `eager_attention_forward`). Fixed: both modules marked `smoke`, and `u2_attn.Hooked`
  supports both APIs. Rule: a test that needs a real model is `smoke`, and it is run
  with `SMOKE_REAL_DEPS=1` against CI's transformers before the push.
- 2026-10-10, Phase 10 OV1: the same again, three days later. `tests/test_p10_ov1_cut.py` built a
  tiny GPT-NeoX outside `smoke`; under the stub the cutter looped over zero layers and 4 of its
  model tests **passed vacuously** (no assertion ran). Caught only because a fifth indexed
  `cut.orig[0]`. Fixed: the model tests moved to `test_p10_ov1_cut_smoke.py`, which asserts the
  model has its layers, and `Cutter` refuses a model with none. The box's transformers 4.57 env
  cannot run the repo (no `hdbscan`, torch import fails), so the smoke tests ran on 4.44 only;
  the nightly covers 4.57. Rule added: a test that builds a model asserts it is real (a layer
  count) before asserting anything about it, so a stub fails instead of passing.
- 2026-11-08, T5′ U1 (I_text's tests): the third time. A tiny Llama for `t5k.forward` was built after
  `pytest.importorskip("transformers")`, which returns the conftest's MagicMock rather than
  skipping; caught because `forward` refuses a model whose attentions are not returned. Replaced by a
  fake LM in plain torch (real attention tensors, no transformers). Rule as above, plus:
  **`importorskip` does not detect the stub**; a test that needs real transformers is `smoke`.
- 2026-10-11: the nightly went red on its first night with `test_p10_ov1s_sign_smoke.py`
  (`test_hook_output_is_the_map[norep]`). Since 4.5x, transformers takes GPT-NeoX's eager softmax in
  float32, so in a float64 tiny model P's rows sum to 1 only to ~1e-7, and the test's `want` added
  each head's value-bias term `c` once instead of `rowsum(P)·c`: 1.7e-7 off at 4.57.6, 4e-15 at
  4.44.2; `noatt` and OV1d's twin passed only through `allclose`'s default `rtol`. The hook and the
  model use the same P (bit-identical); nothing in `DeltaHook` / `Hooked` was wrong. Fixed in the
  tests: `rowsum(P)·c`, `rtol=0, atol=1e-9` (gap 5e-15 under both). OV1's cut test keeps `+ c`: the
  cut moves `c` into the dense bias, where it enters once. The PR's first diagnosis ("the hook adds
  with a float64 P") was a guess written as a cause, and its first fix loosened the tolerance to
  1e-6; `/challenge-pr` on #191 measured the real cause. Rule: before loosening a tolerance, find
  which term carries the gap. The runs on disk used 4.44.2 in float32, so no result moves. The rule's "against
  CI's transformers" is now cheap on the box: `pip install --no-deps --target <scratch>/tf457
  transformers==4.57.6 tokenizers==0.22.1 huggingface_hub==0.36.0 safetensors`, then run the
  `mets` python with `PYTHONPATH=<scratch>/tf457 SMOKE_REAL_DEPS=1`.
- 2026-10-21 (S2 unit 1, G0): the design gated "the read-back K′ has the arm's eigenvalues" at
  1e-6 ‖K‖ on the float32 core the hook holds. (b-schur) leaves near-repeated eigenvalues (gaps to
  7.5e-7 ‖K‖), which float32 rounding moves by √eps: 3.1e-4, while the map was exact to 3e-8 and
  the float64 core's eigenvalues to 2e-10. The gate asserted float32's eigen-sensitivity, not the
  code; one G0 run spent, diagnosed before any change. Revised before the freeze (Blocked 87): the
  map and the exact core gated, the float32 eigenvalues beside. Rule: **a gate on eigenvalues of
  a stored (rounded) non-normal matrix first checks the eigenvalue gaps; near-repeated ones are
  gated in float64 or through the map.**
- 2026-10-21 (S2 unit 1): the smoke bars for the hook were 1e-10 in float64, and under 4.57 the
  constant moved into the bias is off by `(1 − rowsum P)·c` (the float32 softmax, the 2026-10-11
  instance above). The bars now add 10× the measured row-sum gap, which is 0 under 4.44.
- 2026-11-03 (T5 U4a): U4's frozen gate row "the loop: 2 steps equal a hand-written float32
  AdamW, rel 1e-5" was placed at the design without a measurement. On a tiny Llama the loop and
  the reference differ by 1.2–2.5e-5 in float32, each 2.4e-4 from the float64 result (Adam's
  m/√v amplifies op-order rounding where gradients are small), and agree to 1e-14 in float64.
  Caught by the test before any arm; the gate moved to float64 at 1e-10 and put to the user
  (Blocked 133 (ii)). Rule, as S2's G0 above: **a bar comparing two float32 implementations of
  the same arithmetic is placed after measuring each against float64**; gate the logic in float64.
- 2026-11-03 (T5 U4a, `/challenge-pr` on #309, finding 2): the interaction's planted-null test
  compared two rates estimated from 1,000 draws at one fixed seed. At σ 0.05 the true margin is
  0.005 (2M draws), so the outcome depended on the seed (76 % of seeds pass), and the recorded "on
  the line" was one high draw. Moved to 1e5 draws, vectorised. Rule: **a test that compares
  Monte Carlo rates sizes its draws to the margin** (SE well under it), or it tests the seed.
- 2026-12-02 (`claude/p1-lookup-fix`; parked since CI on #386, 2026-11-26):
  `test_sublayer_stream_not_returned_for_base_model` passed only because the base dir was made
  after the `{model}_attn_{prompt}` stream dir (`run_1.py` writes `@attn` as `_attn`), so its
  mtime was newer. The code counted `attn`/`ffn` as variant tags, so both dirs were "exact" for
  a base lookup and `_newest` broke the tie on mtime; when both landed in one instant, the pick
  fell to listing order. The test and the regex came in the same commit (`b948245`) and
  contradicted each other; the test asserted the filesystem's clock, not the rule. Fixed:
  `attn|ffn` dropped from `_VARIANT_TAG_RE`, `_newest` breaks ties by name, the exact tier warns
  when it must pick among several (a bare ALBERT lookup over `_{N}iter_` snapshots), and the
  predicate is tested directly. No `*_attn_*`/`*_ffn_*` run dir exists on any data root, so no
  recorded lookup was affected. Rule: **a test of a tie-break pins the tie, and a test of a rule
  asserts the rule**: the first equal-mtime test passed on the old regex too, because the new
  name tie-break alone made the base dir win (`/challenge-pr` on #414, finding 2).

**The rule now.** A numerical threshold in a test gets its margin measured
across kernels (`OPENBLAS_CORETYPE=Prescott|Haswell|Zen`) and written next to
it. Status: 📋; ✅ CI matrix matches the local interpreters (#63).

- 2026-12-07, #473 (`tests/test_trackC_c8ps2s_torch.py`): a planted test asserted float32 Lanczos's
  *interior* Ritz values to 2e-3, passing here (6e-4) and failing on CI's runner (5e-3). Only the
  extremes converge without reorthogonalisation; the test now asserts those and the weights. Rule as
  above: **assert what the method guarantees, not what this machine's arithmetic happened to give.**
- 2026-12-10, C8′ (s3d): a 70m replay was squeezed beside S4′ U2's queue on the 3080 on an estimate of
  its memory (≈ 3.7 GB), not a measurement. Four launches in 15 min: the first refused on its own
  free-memory floor, the second ran out at the first update under a 3.48 GB cap, the third (one row a
  micro-batch, a numerics change justified only by the squeeze) ran out again in the backward; the
  trainer, paused for each, was resumed by the launcher's trap every time. Nothing ran; the replay now
  waits for the queue to end. Rule: **before sharing a GPU, measure the job's peak
  (`torch.cuda.max_memory_allocated` on the stored run, or the run's own log) and compare it with
  what is free; do not change the recipe to fit a guess.**
- 2026-12-13, C5 M1u (K2) and M1v (K3): both known answers were written as an identity checked at 1e-6 *relative to a quantity that is small in the cases that matter*, and both **refused the first read** on float32 rounding: M1u's compared a share (a ratio whose denominator, the transition's total, was 3.9e-4 against a pair part of −1.0e-2: share −26), M1v's an inner-product identity relative to |d|² when |d| ≪ |h| (the error is |d|·|e|, |e| ≈ 1e-7·|h|). Each refusal was diagnosed from the records, not the statistics, and the tolerance restated on the arithmetic (M1u: raw in units of the float32 rounding scale 2·6e-8·2Σ(|h′|+|h′|)/n²; M1v: relative to |d|·|h|), with a revision note in the design before any statistic was read; M1u's first restatement was also refused (the scale was the pair part, which can nearly cancel). Rule: **a known-answer tolerance for an identity is written as a multiple of the rounding scale of its own terms (eps × the sum of the absolute terms), not as a fixed relative number**; compute that scale in the check, and say in the design which quantity the tolerance is relative to.
- 2026-12-13, C5 M1z (K5) and M1aa (K6, K5): a *structural* known answer (a size match, "the draws differ", a bar on how much of the real patch the placebo covers) was written from what the draw should do and **refused the first read**, three times in two units, each time from a count nobody had made: M1z's size bar 0.9 against a free pool of half the real members (ρ = 0.57); M1aa's "distinct position sets" against a prompt whose pool is used up whole (the positions repeat, the grouping does not), and its ρ bar 0.5 against 0.495 under a random group order (my lean note had the sign wrong), with the code also reading ρ per prompt where the design meant per cell. Each was diagnosed from member counts and equality tests, restated in a numbered revision note before any statistic. Rule (same lesson): **before a structural known answer freezes, count the quantity it bounds on the real inputs** (the free pool against the members, the number of distinct draws, ρ under the actual draw order), the way a numerical one is checked against its rounding scale; the preflight report names the count.
- 2026-12-18, nightly smoke: `test_slq_fast_lanczos_matches_the_slow_one` (C8′ (s2″)) failed once
  (ν₋ 0.310 against 0.228) on the commit and torch (2.16.0) that had passed the night before. The planted
  spectrum held −0.3 and the threshold is δ·λ_top = 0.01 × 30 = 0.3, so one eigenvalue sat *exactly* on
  the cut and counted or not on the runner's last bit; under 1e-7 perturbations of the planted matrix the
  float64 reference flipped too. Moved to −0.6 (8 of 8 perturbed draws agree). Rule (this lesson): **a
  planted value in a test sits well clear of every threshold the statistic applies** (here ≥ 0.2 from ±δ·λ_top);
  compute the threshold from the planted values when writing the test.

## 5. Nobody watches CI, and nothing stops a red merge

- 2026-12-28, -29: **the nightly smoke was red two nights on a version the box never runs.** CI installed
  `transformers` 4.57.6 (the newest under `<5`); the numbers are produced on 4.44.2, and `x19d_train.cores` reads an
  attribute 4.57.6 dropped. The test passed on the box; the rule of 10-21 (run it under 4.57 before the PR) was not
  followed. The file is hashed into the 160m resume state, so that one test is now an expected failure where the
  attribute is missing. A first fix pinned `<4.45` for everyone; `tools/run/sweep.sh` requires 4.57.6, and CodeRabbit
  on #496 caught it.
- 2026-12-27 (#495): **CI went red on a push that skipped `./scripts/check.sh`.** Before the last commit I ran no check at all after appending a page to `status-C.md`, which staled the phase card (rule `phase-card`); tier 0 failed, tiers 1 and 3 were skipped, so the new tests never ran in CI. Found by `/challenge-pr`. At least the third unchecked commit (09-24, 11-12), so it gets code: `scripts/hooks/pre-push.sh` runs the lint tier (CI's first, ≈ 20 s) and refuses the send; linked into `.git/hooks` on this machine (remove the link to undo; `--no-verify` skips once).
**Instances.** `main` has **no branch protection**. #57 and #58 were merged
with CI red. Nightly smoke failed 2026-09-19 → 22 unnoticed.

2026-09-22: **CodeRabbit reviewed nothing from #50 to #68.** Every PR carried
its notice "does not receive automatic reviews because it has fewer than 10
stars", while `CLAUDE.md` said "CodeRabbit reviews PRs". Found by `/challenge-pr`
on #68. Rule: comment `@coderabbitai review` on every PR (Stop step 8).

2026-12-19: **CodeRabbit skipped #489 whole** ("Review skipped: 132 files exceed the limit of 100", reply at
14:35 local, 20:35:07Z, to the trigger). #489 carried #483–#488 plus seven units, so the per-PR trigger above ran but reviewed
nothing. **#488 was skipped the same way (128 files), so its session's 18 new modules (X21, S4′ U3, X19a‴) went
unreviewed too.** Nobody read either reply until 18:05 local. Found at the end of the session. Local `/code-review`s (medium)
of the session's 13 new modules and #488's 18 stood in, recorded on the PR. Rule: **after the trigger, read CodeRabbit's reply**.
A "skipped" reply means no review: split the PR under 100 files, or record the stand-in on the PR.

2026-09-22: #63 (the py3.10 matrix) merged without the re-run STATE.md asked
for after #61; the first py3.10 run with #61 in was on `main` itself (green).

2026-09-29: **the deps tier ran in no CI for 10+ nights.** PR CI ran lint and
pure only; the deps tier (770 tests, every Phase 1d test among them) ran as the nightly smoke
job's last step, which GitHub skips when an earlier step fails, and the smoke
step had failed every night since 2026-09-19 on the known P-I5 red (Blocked
2). The issue said "smoke is red"; nothing said "and the tier behind it did
not run". Meanwhile `scripts/status.sh` printed "check by hand" and exited 0
in every cloud session (no `gh`), so start step 2 reported nothing. Found when
the user asked why PR CI was so fast. The tests passed once run (770 passed,
1 skipped, 176 s, CPU torch 2.14, cloud container, 2026-09-29). Fixed: a `deps` job in
`ci.yml` on every push, the nightly step runs `!cancelled()`, `status.sh`
falls back to the public API and exits 1 when it cannot see.

2026-12-03: **#426–#436 sat in conflict with `main` after #422 merged, so none of them got a
pull_request run.** GitHub starts no PR workflow for a conflicting branch. The push-triggered CI
stayed green and `status.sh` printed only titles, so the Mutation workflow's last run was at
#434's first commit, and #435's and #436's mutation counts (on the code that computes p-values)
were local only. Found by `/challenge-pr` on #436, finding 1. STATE's hazards line already said
to merge `main` into a conflicting branch, but nothing showed the conflict. Fixed: the stack was
merged up from #426 (all clean after STATE's byte cap), and `status.sh` prints a "not mergeable"
line. Rule: **after any merge to `main`, start step 2's "not mergeable" line is read as red.**

2026-10-23: **#261 was red in the deps tier from its first push, through `/challenge-pr` and
CodeRabbit.** Unit 5b added `fig5_count.svg`; `tests/test_trackC_figures.py` (marked `deps`)
still listed four figures. `./scripts/check.sh` deselects `deps`, so it passed locally, and the
user saw only "exit code 1". Fixed by adding the figure to the test. Rule: read `gh pr checks`
before Stop step 9, and a unit that adds an output its `deps` tests enumerate runs
`pytest -m deps` on those tests before pushing.

2026-10-24: **#267 red in the deps tier at its first push, again on that test** (five figures
added; it listed five), and the rule above was not run before Stop step 9: `/challenge-pr` found
it from CI. Worse, the test pointed `FIGDIR` at a temporary folder but not the new PDF folder, so
running it overwrote the tracked `tex/fig/*.pdf`. Fixed: the test reads the figure list from the
draft and sends both outputs to `tmp_path`. A list a test can derive from the tracked source is
derived, not typed.

2026-11-04: **#310 red in the deps tier from the push answering `/challenge-pr` finding 4.**
The new `test_the_floor_gate_reads_the_pair_difference` called `t5h.floor`, which checks
`prompts_hash()` first; `tests/conftest.py` replaces `PROMPTS` with a stub lacking the V1 keys,
so both cases raised `KeyError` before reaching the gate. It failed locally too: the test was never
run. Fixed by stubbing `t5h.prompts_hash`, as `test_b7_activity.py` does. A test written to
answer a review is run before the push that answers it.

2026-11-12: **`claude/c4-u2` carried a red `./scripts/check.sh` for two days, through 9 commits.**
`P-SCH1`'s registration (`6ceacb1`) changed `claims/registry.json` without re-running the three
renderers (`claims/EVALUABILITY.md`, `EXPERIMENTS.md`, `FALSIFICATION.md`), and the segment
commits after it changed `status-C.md` without re-stamping the card. Each segment was committed as a
progress note, not a Stop, so no one ran the check; `check.sh` also stops at the first stale file,
so each fix showed the next. Found at U2's Stop; all four regenerated there. A registry edit runs
the three renderers in the same commit; a mid-unit progress commit runs `check.sh` too.
2026-12-02: `546def0` (#431) was pushed with `check.sh` red (a new test file had no tier marker).
The command ran `check.sh; …; git commit … && git push`, so the check's exit status gated
nothing. It was found from the printed output after the push and fixed in `92c5d55`. Rule: **the
commit is chained on the check's own exit status (`./scripts/check.sh && git commit`), never after `;`.**
2026-11-18, again: `P-SCH2`–`6`'s registration (`87e996b`) was committed after only
`tools/check_registry.py`, so the renderers went stale once more; caught by the next commit's
`check.sh lint`, before any merge. A registration commit runs `./scripts/check.sh lint`, not the
registry check alone.

2026-12-02: **#421 was merged with five accepted, unfixed `/challenge-pr` findings** (its last
comment said "do not merge before then"), as the top of an 11-PR stack merged in one go; the
predicate gap it left on `main` (JSONL writers passing rule 11) was fixed after the fact in #422.
The same session committed `eddd412` with a red `check.sh lint` (phase-card stale): the commit was
chained after the lint with `;`, not `&&`. Rule: chain `./scripts/check.sh && git commit`; a PR whose review
is accepted but unanswered says so in its title (`[review unanswered]`), so a batch merge can see it.

**The rule now.** At session start, `./scripts/status.sh` for `main` and the
nightly smoke; a known red step must not gate the steps after it. Status: 📋
`CLAUDE.md` start protocol; ✅ deps tier on every push; ⚠️ branch protection
needs the user to enable it on GitHub.

## 6. Statistical designs that could not have rejected

- 2026-12-29 (X19t, a Parked row). "Does the turn form with attention's output detached from the loss?" was queued for
  two days as a test of whether the turn needs use. Detached attention gets no gradient, so no weight can move and the
  answer is fixed by construction. Caught when the design was written; the run replaced it with attention's mean output
  and said so. **A queued question gets the same "can it come out either way" check as a design.**
- 2026-12-29 (early steps, the released test). The theory and simulator ran `pythia-410m` at 70m's peak rate, 10⁻³;
  its published config says 3 × 10⁻⁴. The test was calibrated on that simulator, so every planted case passed or failed
  as designed, and the released run then failed three rules for a reason no calibration could show. The rate was already
  written in `MATH_TRAINING_SYMMETRY.md` ("410m's 3 of 3.52"). **A calibration against our own simulator checks the
  rule, not the simulator: read each training constant from the released run's config, and compare one raw quantity
  (how far the weights moved) with the simulator before a released state is scored.** Guard: `tests/
  test_tools_early_steps_rates.py`. Second of its kind after C6 U0's schedule form (a cosine the runs did not train
  under).
- 2026-12-29 (the early-steps released test, `/challenge-pr` on #496): **a rule kept after the finding that emptied
  it.** R3 asks whether the mean-removed E₁ moves; a later section of the same document found the token parts do change
  and that this quantity cannot show it. The rules sit in a docstring, so lint `design-preflight` never saw them, and
  the script had not been run on a known answer. Found before any released state was read.
- 2026-12-28, the audit (`/challenge-pr` on #496, fourth round): **a comparison written to re-test a result, with no
  planted effect run through it.** My rebuild of X22 stage A compared the released inits with the draws' unconditional
  spread and wrote "holds"; stage A's stored 1.1× sets read inside it and 2× barely outside. The planted sets were on
  disk and took a minute. An audit that can only agree is not a check: run the original's planted case through the
  rebuild first.
- 2026-12-28: **a planted null that the statistic does not treat as null.** X19t′'s amended T2 used a permutation
  of attended token identities as its null and a "random identity" write as its planted null. The planted null failed
  4 of 4 on `H8`: attention mass goes with token identity, so any write with a non-zero mean direction scores outside
  a permutation that breaks that pairing. The calibration gate did its job (refused); it was written in minutes,
  before output, and never run on a planted case before the freeze. Same shape as the sign rule it replaced: neither
  was tried on data before it was frozen. With X22's X4 control (below) that is three in a day, so it got code: lint
  `design-preflight` asks a new freeze or amendment for a "Tried before the freeze:" line. Its first version read
  the freeze's date and missed five ordinary phrasings (`/challenge-pr` on #496, fourth round); it now reads none.
- 2026-12-27, X13 (g): **a knock-out designed at states that had nothing to knock out.** The design read B_P's window
  "(264, 280]" (onset is 280) as holding 264, froze the knock-out at 264 and 272, and pushed it; both cells could only
  read "no break to read". C4pdf's stored records list the breaking states and were not read first. Seen at the first
  cell, amended (280 and 288), re-run. Rule: **before an intervention is frozen at a state, print the quantity it is
  meant to remove at that state from the stored records.**
- 2026-12-24, X16 unit 4 (`/challenge-pr` on #494, finding 1): **a statistic whose window grows with the thing it
  dates.** ρ̂ over (t, 2t] asks whether a sign held for t steps, so a drift that never changes is "dated" where the
  window outgrows it; the word written was a relation between two events. The gate planted a permanent share and one
  switched off once, never the rival: the same process for the whole run. Rule: **before a word says when something
  changes, plant the stationary process and check the rule finds no date.**
**Instances.**
- 2026-12-24, X19c′ (`/challenge-pr` on #494, finding 2; before any output): **the planted null was drawn from the
  bar's own generator.** Five held-out draws read against twenty draws of the same kind could fail at most 1 time in 30,
  whatever the data or the wiring; the design said "a held-out draw is not among the bar's draws, so this can fail", and
  the only test where it failed planted an input the runner cannot produce. Third time (C10 U4's fix on 12-15 is
  itself this shape; X19c), so it got code: a design with a planted null says which fault it would catch ("Planted null
  fails if", lint rule 16). Rule: **a planted null is something that would read positive if the design were broken in a
  named way, and the test that fails it uses an input the runner can produce.**
- 2026-12-21, X19c (frozen 12-20, read 12-21): **a null that is itself an effect, and a planted null that cannot
  fail.** The design's nulls (a repulsive projection on a random span, same rank and same c as the arm) were meant to
  show what "no span" returns; they returned 0.84–0.86 of the flip's NLL, more than the planted half-undo (0.79), so the
  gate refused and the frozen bars could not be read. Nobody had run one null before the freeze, though it costs one
  0.8 s pass. The same gate's planted null read each of 20 draws against the other 19 and asked for 19 "not replaced":
  at most one draw can beat the other 19, so it passes by construction, the 12-15 U4 pattern below, written again three
  designs later. Rules: **before a design freezes a bar "beyond all nulls", run one null and one planted
  intermediate effect and check the effect clears the null (an input read, not an output); a planted null is a draw
  the reference set did not include.** Its `/challenge-pr` on #493 added three: the random nulls shared ≈ 39 % of the
  span they were the null for (a rank-50 draw in a 128-dimensional frame), so **a null for "this subspace" is drawn
  outside it or its overlap is stated**; the write-up compared arms "per unit of energy" when the return is not linear
  in strength (the half-undo, a quarter of the energy, returned 0.79), so **arms at different strengths are compared on
  a dose curve, not by a ratio**; and the code that placed the design's open choices was committed with its records,
  not before (the 12-20 U2r rule, "commit before running", missed again a day later; the hash in the records showed the
  choices were in the run's code). Rule: **commit the runner before its first GPU pass.**
- 2026-12-20, C10 U2r (`/challenge-pr` on #490, findings 1–3): a planted null took its step noise from
  "the flat start" (steps ≤ 64), pooled over runs, two of which (F, F′) have their dip inside that window.
  The pooled noise was 18× A0's, and the null "failed" (0.068) because of it; with A0's noise it passed.
  Both rates sat within Monte Carlo error of the bar anyway. The record's label also named the null rather
  than the run that actually made L3 unread. Then the design, code and record went into one commit, so
  "written before any number" could not be checked. Rules: **a noise window must exclude every run's
  effect, not just the typical run's; at a bar, report the Monte Carlo error before calling pass or fail;
  commit the design before running even for a post hoc CPU read.**
- 2026-12-15, C10 U4's calibration gate (caught by a CPU smoke test before any GPU pass): the planted
  null read each of the 20 matched controls against the other 19 and asked for ≥ 18 "as its controls".
  The smallest and largest of 20 values are always extreme, so that count is always exactly 18: the
  null could not fail. It was replaced by 5 further matched draws with their own seeds, each read
  against the 20 (≥ 4 of 5). Rule: **a planted null is a draw the controls did not include; reading
  controls against each other measures only their order.**
- 2026-12-06, C8′ (p) (`/challenge-pr` on #469, finding 1): the dose curve's rule read "graded"
  when the new midpoint dose's S fell between the two bracketing doses' S plus or minus the bar. Those
  two were already on record (0.53, 2.33), so "graded" covered about 79 % of the possible midpoints,
  and the label "no threshold" was close to fixed before the run. The transient was present at all
  four doses, so whether it switches on was not testable on that ladder at all. The write-up said "a
  size, not a switch" and was reworded. Rule: **when a rule's labels are written with some of its
  inputs on record, state the share of outcomes each label covers given them, and put the new runs
  where the open question sits (here, below the lowest dose).**
- 2026-12-06, C8′ (o″) (`/challenge-pr` on #468, finding 3): the design spent ≈ 1 GPU-h on a twin
  and put 30 % on the label "B_K↑'s order only". By the reader's own identity, raw = D − G_R. The
  raw contrasts on BKR's order were already on record (0.28–0.98 over τ), so that label needed the twin's
  count to *fall* by ≈ 0.3–0.4 with the step, against +0.13 on the other twin. The run's real
  information was G_R's sign and size. Rule: **when a label is a known part minus an unknown
  part, compute in the design how large the unknown part must be to flip it, and set the lean
  from that**.
- 2026-12-05, B7′ unit 2 (`trackB_circuit/design-B7p.md` "Unit 1c"): the read crashed at step
  512, in the frozen-rule beside run that unit 1b added. A cell had entering heads but no distant
  layer read, and `cells_p` indexed `_far`'s None. B7's `cells` used a NaN array there; the port
  dropped it. The gate runs `run_step_p` on planted stacks, where every cell has distant layers,
  so it never reached that path, and the beside run exists only in the read. It refused loudly,
  with no wrong number. Cost: a fix that changes the module's hash, and a 2 h re-gate before any
  real cell. Rule: **when porting a function, carry over every fallback the original has for an
  empty input (None, [], NaN), and give a code test each case the gate cannot reach.** The test
  `test_cell_with_no_distant_layer_read` now does.
- 2026-12-05, B7′ unit 1c (#455's `/challenge-pr`, findings 1 and 5):
  - **A measure that could not tell.** The pre-stated "hides" share counted R cells whose five's
    P − N0 point estimate was > 0. That is a sign test on noise of ±0.003, so its own null arm
    (G16r) scored 0.405 against the ½ threshold.
  - **An arm planted at the wrong size.** G16, the arm the "carries" reading rests on, planted
    the five at P − N0 0.79. The real five are at a median of 0.24 (`check5`, already on record).
  - Cost: two more arms (G16w, G16v) before the read. Rules: **a pre-stated measure on a row-0
    point estimate gets a null arm, and is read as a size**; **an arm meant to stand for the real
    case takes its effect size from the real record when one exists**.
- 2026-12-04, `P-ST1`'s readability (`p7_motifs/status-7.md` "`P-ST1`'s readability from the
  real spectra"): two calibrations measured on small flat synthetic clouds (d 160, n 64, 16
  occupied dimensions) were carried to 410m's cells. B-pre (2026-10-13) read the ratio-to-rate
  table there, and the gate's α plateau (rate 1.0 over 0.17–0.24 × spread, `steering_gate.py`) was
  assumed to travel with the data because α scales with the spread. Placed on the real spectra, the gate
  gives 0 informative pairs at every ratio the table called readable (≤ 4), the rate's dependence
  on the ratio reverses, and the α window is narrow and moves with each cell's effective rank (an
  injection orthogonal to the cloud raises ER only below exp(h(q)/q), 69.3 at 0.2). The first extrapolation was flagged as one in B-pre's own table and
  parked for seven weeks while the row stayed "the registered row that can genuinely lose"; the
  second was found by `/challenge-pr` on #450, not by the author. Rule: **a calibration
  quoted for a real design point is re-measured on that point's own spectrum (or the nearest
  stored stand-in) before a decision leans on it; an extrapolated table is a caveat, not a
  reading.**
- 2026-12-02, C8′ (o) (`status-C.md` "C8′ (o) on one page"; `design-C8po.md` D3): the label's
  word ("timing") rested on A-fade, an assumption the design called untestable here: "within an
  arm, offset and age move together". The word also rested on a second assumption the design never
  stated: age adds the same amount to every arm. Two things were missed. Across arms, the two
  assumptions together bound the difference of rises, and the read's own per-state counts broke
  that bound on one order. A fresh-context review found it (`/challenge-pr` on #428, finding 1).
  The author's close-out page had written "nothing here chooses between them". And a no-overshoot
  arm on the late arms' schedule (A0, on disk at 320 and 384) was found only at the close. The rule
  earned the word, and the data contradict what it rests on. Rule: **when a label's word rests on
  assumptions, the design writes them all out, then derives what each one, and their conjunction,
  implies for the quantities the read will print, and lists the controls on disk that could test
  them. "Not testable here" is written only after that.**
- 2026-11-29, C8 U4 (`status-C.md` "C8 unit 4"; `design-C8.md` "U4 as frozen"): the producer's
  smoke run read real arm states (F¹ 0 and 4, both in V-a's range) before the freeze was pushed.
  The rule file had been written first and was not changed, so the exposure is disclosed, not
  fatal. But a smoke run on a planted or control state would have tested the same code paths
  blind. And the rule was never tried on the controls, though KU was cheap on them: A0, with no
  transient, separates KU's minimum from er_mid's (er_mid 48, KU 128), and B_O and B_K join them (258).
  That is the coincidence V-a tests, failing in both directions with no transient. B_O and B_K
  also pass V-b at B_P's window (`/challenge-pr` on #391, finding 1). Both were visible before
  any with-transient arm was read. Rule: **a producer's smoke run reads a control
  or a plant, never a state the rule will read. A coincidence rule is tried on the controls before
  it freezes.**
- 2026-11-29, C8 U3 (`status-C.md` "C8 unit 3"; `design-C8.md` "U3 as frozen"): two of U0's
  constants were never checked against the numbers on disk. B_K↑'s tolerance, "within the spread
  between B_P and B_P²", is 1.3e-8, because the replicates are bit-near. No factor placed by
  secant can meet it, and the user replaced it with 0.05 × (B_P − B_K) before placement. H-w was
  set at s = 1, a step that F², F¹ and F¹′ never saved, so it is read at s = 4. There the
  replicate spread (2.8e-8) makes the check pass for any change at all. Neither was a failure of
  output, since both were caught at the freeze, but both were visible at U0 with one `ls` and one
  difference. Rule: **a tolerance named as a replicate spread is computed at the design, before
  it freezes, and a check's step is confirmed saved on every arm it compares.** A spread that is
  bit-near says the check has no power, not that it is strict. H-up's "apart from B_K at 257 /
  260" had the same flaw (spreads 7e-10, 1.5e-9; `/challenge-pr` on #392, finding 3). Only its
  reach at 272 constrained anything.
- 2026-11-27, C8 U2 (`status-C.md` "C8 unit 2"; P-SCH9; `/challenge-pr` on #390, findings 1, 2):
  R_ii's bar was θ · 38/η at the re-runs' flat 1e-3, and its premise was that BK2 stays below it.
  BK2 starts from A0's step 256, where A0's rate is 1.79e-4 and its own threshold 5.6× the bar.
  Edge-of-stability, the bar's own theory, puts that state near its threshold, so over the bar.
  The schedule showed this with no λ (measured: 7.6×). The rule was also "first crossing". After
  a fresh Adam, λ_P is highest at the start (F2 156× at step 20, BP2 523× at 257), so no bar could
  have read "at the onset". The entry could not have held. The first push of the write-up then
  called it "the instrument's scale", which the same numbers contradict. Rule: **a premise about a
  control under a bar from theory is checked against the control's own schedule. A first-crossing
  rule is tried, before the freeze, on the shape that defeats it: a peak at the start.**
- 2026-11-27, C8 U1 (`status-C.md` "C8 unit 1"): (i)'s rule was fixed in full at U0 with its
  block counts checked (`c8_thresholds.py` (2)), but only on the read arms' spans. The gate's
  stand-in B_K has a 128-update log, too short for B_P's 24-update window at 3e-4. And the grad
  spike (g_s > κ · median of the trailing 8) had never been tried on a control's log in the
  windows chosen. There the grad norm is falling: the restart's tail on B_K, the early fall on
  A0. So a κ^1.5 plant was found at 12.5–75 %, the gate failed, and the unit spent itself on a
  refusal. Control logs are not blind, and a minute on them at U0 would have shown both. And κ
  was placed on Δ ln g, which is trend-free, while the detector compares g_s to a trailing
  median, which is not. The constants' log (A0's late updates) is ≈ 10× quieter than B_K's
  window (`/challenge-pr` on #389, finding 2). Rule:
  **a gate's stand-ins get the same arithmetic checks as the read arms, and a detector relative
  to a trailing baseline has its power tried on a control's log in the real windows before the
  design freezes.**
- 2026-11-23, C4′ (d)+(f) U0 (#371, `/challenge-pr` findings 1, 2): the design built its dose and
  step bands from F's onset as a point (48) with C4's ρ floor (1.25). F's grid holds 32, 48 and 64,
  so the onset is an interval, C4's own `rho_at` widens to 1.5 there, and at a half rate the two
  bands meet: (d)'s headline arm could not have told a dose from a step. The onset was also 64,
  not 48, at one of the three gated arms, which moved F⅒'s band past the proposed horizon. Both
  were readable from records already on disk. Rule: **a band built from a reference date carries
  that date's grid interval, and the design checks the bands are disjoint on the reference's
  actual grid, per gated arm, before choosing horizons**.
- 2026-11-23, C4′ (e) U1 (#367, `/challenge-pr` findings 1, 2): lean e2 pooled every fall "from
  V's date to 4000". That window is 22 saved steps on F and 11 on A0, so F's early stage outweighed
  its end state. Pooled, it read "split by schedule"; by step, both schedules end in the same
  mode. Lean e3's collapse half compared the arms at the same step while A0 had not yet moved
  from its init, so it could only measure F's drift. Both were fixed before the freeze could have
  caught them, and the records already held the per-step answer. Rule: **a lean pooled over a
  window says how many steps each arm puts in it, and a same-step comparison checks that both
  arms have moved**.
- 2026-11-08, S4 U1 (a refusal blamed on the steps when it was the toy's; caught by the gate's
  first late run, before any date): in U1, R2 and R3 refused the gate at steps 1–2 because plant B
  was not seen by the uncentred count. The writeup set those records aside as "steps that test
  nothing designed". Blocked 149 then recommended a new window and "R2's gate at its new steps,
  about 10 GPU-minutes", as if a new window would change that. At 6876 and 29101 plant B reached
  only 0.14–0.17 at dose 0.5 (0.4 needed). The gate's thresholds were 410m's, and the design's
  "Worth challenging" said so. One 10-second gate run at any late step would have shown it before
  the user decided. Cost: a decision (Blocked 149 (ii)) that dates nothing. Rule: **when a gate
  refuses, check whether the refusal moves with the cause you blame before you put a decision to
  the user.**
- 2026-11-08, N1 U1 (a gate arm that could not fail, and a null never sized; caught by the gate's
  first output, before any count): design-N1 planted B by setting a token's z to z* exactly, so its
  statistic (closeness to z*) sat at its maximum by construction, and the Haar null it was compared
  with was never sized: at layer 0 random rows of the neuron's norm stay 20–29 MADs from z*. The
  P± arms were sized by nobody either: a perfect token indicator clears the Haar null by 1.0–1.7×,
  and one cell failed by less than the threshold's own seed-to-seed spread (4.64 vs 4.70; 4.55–4.70
  over four seeds). P−'s plant was P+'s negated (the same statistic) and the held-out rows came from
  the null's own distribution (~5 % by construction), so of four arms one was live (`/challenge-pr`
  on #328 found both). Both were readable from one layer-0 matmul (4 s) before the freeze; the
  design's own "Worth challenging" named the cause (random rows ignore the stream's large
  directions) and `/challenge-pr` on #327 put the gate in without asking its margin. Cost: N1's
  last unit ends without Q5, Blocked 145. Rule: **before a gate freezes, compute each planted
  arm's statistic and the null's threshold once on real data, write the margin beside the arm,
  and drop an arm whose plant sits at the statistic's maximum by construction or repeats another arm's
  statistic** (the T5′ U1 rule below, applied to a margin).
- 2026-11-07, T5′ U1 (a gate leg frozen without its SE estimated; caught by the gate, on its first
  output, before the batch): G6 asked the held-out ICL score (20-token windows, 64 sequences) to
  fall ≥ 4 SE on `pythia-410m` by 143000. Nobody estimated the SE before the freeze, though one
  checkpoint's forward pass takes seconds: the per-sequence SD is 1.19 nats, so SE 0.14 against a
  0.26 effect, and the same 4 SE floor would have refused ICL's dating on every run. Two review
  passes (`/challenge-pr` on #317 and the freeze) read the floor's logic, not its size. Cost: one
  refused gate, Blocked 139, seconds of GPU. Rule: **a gate leg or floor on a noisy statistic is
  frozen with its expected SE written beside it, from one real checkpoint read before the freeze**
  (the U4a rule below, applied to a SE).
- 2026-11-03, T5 U4a (a frozen floor checked against data that was already on disk; caught by its
  own gate row before any arm): U4's bar floor 0.1 was frozen, and its check, 2·SD of ρ_mid over
  `pythia-410m`'s ten seeds, was put in the gate rather than read first, though the read takes
  minutes. At 143000 the seeds split into two groups (2·SD 0.153, largest pair 0.1996), so the floor
  sat inside the known spread, and 2·SD understated what the rule compares (a pair). Cost: one
  Blocked item (133, decided (d): floor 0.2 and a third seed, +8.3 GPU-h). Rule: **a placed floor
  that has a cheap outside check is read before the freeze, and is checked on the statistic the
  rule uses** (here a pair difference, not an SD).
- 2026-11-04, T5 U4a (the same floor, then reported as a pass; caught by `/challenge-pr` on #310,
  finding 1): the new floor 0.2 was set from the largest pair (0.1996), and its gate row on those same
  records was written "pass", though it could not fail there (margin 4e-4). Cost: wording in STATE and
  status-T. Rule: **a check against the data a bar was set from is written "placed, reproduced", not
  "passes"**.
- 2026-11-02, T5 U3's split (a positive control whose plant moved the model; caught by the
  gate itself, on the first output, before the batch): the planted o_proj bias was frozen at 0.5 ×
  the median token norm in every block of `-32m`, and the gate asked the bias path to hold ≥ 0.9
  of "the planted component". The author fixed that as the model-level difference (planted less
  unplanted write component), without computing what the plant does to the model. Sized on the
  middle states' median norm, it was as large as block 1's whole stream: the cloud reaches mean
  cosine 1.00 at state 1 and the MLPs write a new constant, near-orthogonal to the bias and up to
  35 × its norm, so 0.95 of the difference is mlp_const and the bias path 0.125. The split was
  exact; the gate measured the model's response. **The author then misread it as the MLPs
  "relaying" the bias**, in four files; `/challenge-pr` on #303 (finding 1) caught it from the
  stored components (b at cos 0.2–0.4 to u), and the MLP vector's angle to b (≈ 0) was then
  computed. Cost: one refused gate, one misreading corrected, a decision (Blocked 131), seconds of
  GPU. Rule: **a plant's size is checked against the quantity it perturbs at every point it enters
  (here each block's norm) before output, and a model's response to a plant is measured, not named,
  before it is written; a plant that changes the regime tests the model, not the instrument.**
- 2026-11-02, T5 U3's first read (a rule that assumed its derivation exists everywhere; caught
  by the producer's own refusal, before the reading): the rule moved T2's preflight along 14
  steps and "stated before output" only that the two ends pass and fail. T2's arms are derived per
  step (B's dose from the uncentred count, the B-matched τ from the centred one), and at 4 of the
  14 steps the derivation refused, so (i) had no value there and the rule said nothing about it.
  The reader was amended after the batch and before the reading (both ways reported; they disagree,
  2340 vs 4369, both "with the rise"). **And the author read two of the refusals wrong**: at 3198
  and 3738 "no τ" was `c2_seeds.b_matched_tol`'s search bound (τ ≤ 1e-2, a code default), not the
  count; the τ was 1.1e-2 and the arm passes there. Written up as "no τ exists" and "passes through
  2002"; caught by `/challenge-pr` on #302 (finding 1; it is also LESSONS 11). Cost: two post hoc
  amendments and a re-read. Rule: **a rule that re-derives a quantity at each point of a new axis
  says, before output, what a refused derivation reads as; if the cost is minutes, run the
  derivation alone across the axis first; and a refusal is read for what refused (the count, or a
  bound in the code) before it is written as a property of the data.**
- 2026-11-01, T5 U2b (a gate that could not pass; caught while writing the rule, before any
  output): Blocked 126 (a) proposed T2's planted gates at trough steps with "pass = T2's own bar",
  and T2's bar needs every arm's re-init rate ≤ 5 %. The re-inits are the null population at
  every trained step, and unit 1's record already had 3 of 4 arms at 6.2–8.9 %, so the proposed
  test would have read "fails" whatever the trough showed. The rule was rewritten to label the
  trained part (A, B) and report the full gate beside. Rule: **before proposing a re-gate on a new
  population, list which terms of the gate read that population; a term that reads only a fixed
  one decides the outcome in advance and must be reported, not counted.**
- 2026-11-01, `CLAIM-C`'s n = 20 rescore (`p1_mstate_tracking/status-1.md` "`CLAIM-C` closed"):
  the calibration deferred since 2026-09-19 took 25 minutes and the gate refused for a fourth
  reason: at sign homogeneity 0.875 even a perfect result would not survive the correction, at the
  frozen 5000-pattern null (rate 0.145) and at the exact null's floor (0.076 at 1.9 × 10⁻⁶). The
  phase synthesis had already said `CLAIM-C` "cannot decide at its measured sign homogeneity";
  the gate needed six weeks to say it itself, because the attainable-E arithmetic and the
  correction table live in different files (§3.46's coupling, again). Then Claude ran the gate
  beside at `--n-perm 1000000`, got a p (0.99956), and reported it as "the gate emits INSUFFICIENT
  at a finer null"; the regenerated dry run showed the sampled floor (10⁻⁶) sits below the exact
  null's (1.9 × 10⁻⁶), the floor of the null the correction curve was simulated on, so the curve
  was read outside its support (`/challenge-pr` on #296, finding 1, which also showed a perfect
  table would have passed; fixed: the lookup is clamped to the exact floor). Rule: **a correction
  calibrated on one null is read only at p that null can produce; clamp to its floor**, and a
  gate's attainable-decision check belongs beside the design, before the data, not in the scorer.
- 2026-10-31, C6 U0 (a schedule that could not lose; caught by the design's own planted test,
  before any output on the run): the first rule read the run under each schedule's own plateau
  window and let a count that came out "unreadable" there (plateau 0, or already high in the
  schedule's early set, 92 (i)'s one-model rule) drop out of the joint. But a zero plateau under
  step is exactly what a stretched run shows, and a count high at 1000 is exactly what a run on
  step shows under the instantaneous map, so step could never exclude instantaneous and
  vice versa. Rule: **when a reading maps a reference profile onto a new run, every part of the
  mapped profile (low early, a plateau, the rise in the band) is a prediction; failing any part
  is "inconsistent", not "unreadable"; plant each hypothesis as truth and check the others lose**.
  `design-C6.md` "The reading, frozen". That planted test used step functions; **re-run on the
  ten seeds' real profiles** (`c6_warmup.calibrate`), the fixed rule still let step's plants
  survive cumulative 9 times in 10, from two things only real profiles show: with "any gated
  arm in its band" over a band pooled across arms, the centred count fit every schedule on
  every seed; and the window read at grid_of(m_h(4000)) = 16 000 under cumulative holds 70m's
  state at 8000, where V rises a second time. Rule: **calibrate on the reference's own
  profiles, not only on idealised ones; per-arm references, and every arm must fit**.
- 2026-10-25, B7 unit 2 (a planted gate homogeneous where the real input is not; found by
  `/challenge-pr` on #276 after the real grid was read): every planted arm put one partner map in
  every head of every prompt, at every row. On the real rows two prompts carry about 0.9 of
  mid-depth's condensed rows from 8000, and 0.85–0.94 of theirs sit on one newline (a second sink,
  known since this file's lesson 3 and never checked on B7's rows), so "depth-local persistence"
  mostly means "kept on the sink", and the 7-prompt bootstrap swings with which of those two prompts a
  draw holds (22 of 155 descriptions move with h\* held fixed). Claude first blamed the
  interval's re-choice of h\* and sized it with a filter that can only narrow an interval (wrong
  twice; the reviewer re-ran it). Rule: **before a gate freezes, read the real rows' composition
  at one step off the grid (each prompt's share of the rows, each prompt's most-attended key) and
  plant what it shows (a second sink, prompts that differ); and a diagnostic that changes two
  things at once (re-selection and draw size) sizes neither**. `status-B.md` "B7 unit 2".
- 2026-10-25, B7 unit 1b (a new arm pre-checked on its statistic, not its pass rule, on a
  simplified input; seen in the gate, before any real cell): G1 at the minimum entry was added for
  N0's bias. The PR's scratch numbers and this session's pre-gate GPU check both read N0 and r, and
  the GPU check used one constant sink (0.3) for every head, so every head pair kept the same 50
  thinned rows. With the real per-head sinks the thinned sets differ. Under G1's 16 identical
  heads, the count-based leave-one-out h\* then picks, for each held-out prompt, the head with the
  fewest rows there, so the matched pair sums to under 50 and 16–18 of 23 cells do not enter (8000,
  143000). N0's bias was fixed in every read cell. Rule: **a scratch pre-check of a new gate arm
  runs that arm's own pass check at the real design points (real sinks, real counts), not only the
  statistic it was added for**. Blocked 112.
- 2026-10-25, B7 unit 1 (a null estimated from the statistic's own rows; `/challenge-pr` on #272,
  before any real cell): N0's offset profiles are built from the same jointly condensed rows P is
  counted on, so each row's own agreeing pair enters Σ p q and N0 rises by ≈ P/m. Check 6 and the gate's
  null arms had P at chance, and the persistence arms had full rows (m ≈ 200), so the bias stayed
  under 1 %; at the 50-row entry it is 0.3 and G3 fails. Rule: **a null estimated from the same units
  as the statistic is checked under the planted effect at the smallest admitted count, not only under
  the null; a plug-in Σ p q over the same sample becomes a U-statistic over different units**.
- 2026-10-25, B7 unit 1 (a bias band applied per cell; seen on planted data, the gate passed):
  G2's "|P − N0| ≤ 0.25 · N0" was set to catch a biased null (the first proposal's N0 sat at half
  of chance), but applied to each of 23 cells it also counts each cell's sampling noise (P ≈ 0.008
  on 23k–45k rows). The gate's seed put the worst cell at 0.244; a scratch run on another seed, at
  0.287. The bias itself, pooled, is −3 to −5 %. The arm passed by seed, not by margin. Rule: **a
  band meant to test a null's bias is applied pooled, or set against the statistic's sampling
  spread at the real row counts; a per-cell extreme over a family is checked on more than one
  seed before the gate freezes**.
- 2026-10-22, C2 unit 3c (a tolerance set by one null unit): the null-matched centred arm matches
  the re-inits' uncentred violation rate at 1e-3. On GPT-2 small that rate is 0 (every re-init
  drop is negative), so the arm became the single largest of 252 re-init centred drops, 3.3× the
  next. The preflight gated it and it passed; the design table even noted it was "25× Pythia's".
  On 4 of 5 seeds the frozen label "consistent with step" survived only through that arm; at the
  next re-init value it reads "neither" (`/challenge-pr` on #258). Rule: **a tolerance matched to
  a null rate refuses when that rate is 0 (or rests on fewer than a handful of units), and a
  frozen widening rule is checked for which label it can hold up, not only which it keeps**.
- 2026-10-21, S2 unit 2 (a frozen gate that could not be built, and a guard that refused its own
  positive controls): G2's planted effect zeroes 10 heads, and its frozen controls were "doubly
  matched": the only edit with ‖D‖ = ‖K‖ and ‖K + D‖ = 0 is −K, so all 40 controls were the arm
  and G2 would have failed by construction. Found writing the code, before any run; the user
  chose a layer-matched head null. Then the gates showed the one-sided displacement guard
  withholding both planted effects (G2 at 3 of 4 steps, G3 at 3 of 5), because a structured
  edit moves the stream further than random edits of its weight norm; the guard became
  description (Blocked 88 (a)) before any arm ran. Rule: **before freezing, build each
  control for each planted effect on one real unit and check the matching constraints leave
  it any freedom; and a guard against a confound must be run on the planted effects too,
  since a guard that also fires on known effects reads nothing.**
- 2026-10-21, S1 unit 3 (a reading pinned at its bound; `/challenge-pr` on #245): R3's attractive
  share is ≥ 0, and at 1000–4000 every Haar subspace read exactly 0 in 18–20 of 24 layers, so
  "more repulsive than random" could not show and any attractive part counted as "less
  repulsive". Read first as a finding for QK. And S, drawn from the heads it compresses, made
  the OV families' Haar comparison biased by construction, which steps 0–128 cannot bound. Rule:
  before reading "outside the null's range", check the range is not at the statistic's bound,
  and that the object being compared was not selected from the data it is compared on.
- 2026-10-21, S1 unit 2 (a plant that changes what the data hold fixed): G4's additive plant
  raises each planted head's dimension, so tr P̄ rises and χ = (tr P̄² − E₀)/(tr P̄)² falls by
  2εχ₀ on that alone; on QK's concentrated pools (χ₀ 1.3–1.8e-3) that outweighs the plant at
  every dose to 64, and G4 failed there. Derivable before the freeze from unit 1's PR (344, 412);
  the design called χ "additive under a plant" without the first-order check. The singular
  families' data never change a head's dimension. Worse, `/challenge-pr` on #244 re-scored the
  saved draws without the dilution: 0.97–1.00 of the Haar response everywhere, so a random
  direction added to k heads overlaps any pool alike and the gate could not see the pool at all;
  only the dims-kept plant (G4r) depends on it. Rule: **a planted control changes only what
  the statistic is meant to see; list what else the plant moves (dimension, trace, norm) and
  expand the statistic to first order in it before fixing the bar; and check, on the stored
  draws of a dry run, that the plant's response differs between a null carrier and the real
  one, or the gate measures the plant, not the instrument on the data**
  (`trackS_subspace/status-S.md` "S1 unit 2"; math check fact 6).
- 2026-10-20, S1 unit 1 (a count at a threshold the spectrum is dense at; `/challenge-pr` on
  #243, finding 1): S1 counted P̄'s eigenvalues above the null's maximum, and G3 asked that 4
  planted directions raise the count by 4. At a trained step the eigenvalues sit about 1e-4
  apart through the threshold, and by interlacing a strong plant takes one slot while the
  remaining spectrum keeps N or N − 1 above it, a near coin flip, so no dose could pass. The
  pre-freeze read already showed 79–89 eigenvalues above the threshold at 8000; the preflight
  tool could not flag it, because R1 had one value per step, not a unit population. Rule: **a
  count above a threshold is gated only where the spectrum has a gap at the threshold; check the
  spacing there before freezing a count** (`trackS_subspace/status-S.md` "S1 unit 1").
- 2026-10-20, S1 unit 1 (a tolerance below its own metric's floor): G0 compared subspaces by
  sin θ_max = √(1 − σ_min²), which cannot resolve below √eps ≈ 1.5e-8, against a placed
  tolerance of 1e-8; a correct instrument read 5e-8 and failed. Replaced by ‖(I − UUᵀ)W‖₂ (1e-13),
  tolerance unchanged, before the full gate ran. Rule: **a tolerance is placed against the
  metric's own floor, checked on an exact case first** (`trackS_subspace/status-S.md` "S1 unit 1").
  Beside: the preflight tool's first design use (S1, same day) refused per-unit verdicts before
  the freeze, and the design changed to counts; the shape it was built for, caught in time.
- 2026-10-19, A3 unit 2c (a check that a correct answer fails half the time): the re-derived
  floor was the bare 95th percentile of the null's ref / σ, then checked at ≥ 95 % on fresh
  draws. A correct floor passes that about half the time; E2 failed it (0.936) and was refused,
  and the fix (the percentile's 95 % upper bound) came after seeing the failure. Rule: **a floor
  derived on draws and checked at the same level on fresh ones needs a margin (an upper
  confidence bound) chosen before the run** (`trackA_force/status-A.md` "A3 unit 2c").
- 2026-10-19, A3 unit 2 (a calibration on noise the data do not have): `a3_locator.py` calibrated
  the half-rise floor and power on iid noise of one size at every step. The real rows' spread
  grows 10⁴–10⁵-fold from step 2 to 4000, so at their own design the effect arm could not place
  early moves and E2–E5 were refused. Before a synthetic calibration fixes a constant, print the
  real rows' per-step spread and calibrate on that shape (`trackA_force/status-A.md` "A3 unit 2").
- 2026-10-18, B2's re-gate (a dose below the statistic's floor): `/challenge-pr` on #219 asked
  for G3's 9-step dose curve to start at the 70th percentile. With the two-sided |p − ½|, the
  null's mean is exactly ¼, so a set held at the 70th scores 0.20 and ranks below a typical
  random set. No number of steps could have seen it. A synthetic run before the batch showed this.
  The dose stayed in the run, labelled as below the floor (`tools/math_checks/b2_two_sided_floor.py`;
  `trackB_circuit/status-B.md` "B2 unit 1b"). Check a planted dose against the statistic's null
  mean before reading its 0 % as low power.
- 2026-10-17, B2 design (a null band that every trained value leaves): the proposed member
  statistic ranked "share of member cells outside step 0's 2.5–97.5 % band" against random head
  sets, and every gate arm ran at step 0. At d = 1024 a random head's attractive share
  concentrates: the band is 0.4963–0.5037, and 99.7 % of all heads at step 512 sit outside it, so
  members and random sets both score ≈ 1 and tie; the statistic could not have read "members
  differ" for any column (`/challenge-pr` on #218, finding 1; confirmed on the stored OVs). One
  read of the population at one trained step, before writing the rule, would have shown it.
  Rule: **before a null band is frozen, read where the population at a trained design point
  falls in it; a band that nearly everything leaves is a "moved" mark, not a null, and at least
  one gate arm runs at a trained step.**
- 2026-10-17, A2 unit 5 (a positive control that could not pass): the ablation rule needs the
  planted arm to *raise* the share of blocks where energy rises, but in the planted G1 stack that
  share is already 1.000 unablated, so (iii) fails by construction and the calibration fails
  with it (`trackA_force/status-A.md` "A2 unit 5"). One unablated pass, before the freeze, would
  have shown it. Rule: **before a rule with "raises X" freezes, read X on the planted control
  unablated and state its headroom**; a readout at its ceiling (or floor) is not a readout.
- 2026-10-16, B2a unit 2 (a rule fix gated on planted arms only, and a smoke test on real data):
  Blocked 51 (a) closed the reviewer's band with "positional only if TV(full) ≤ 0.05", checked
  against G2, whose planted profile M1 fits exactly. A real positional head is not fitted exactly:
  a one-head smoke test of `b2a.py real` (run to catch bugs before the 20-minute gate, since the
  gate binds the code hash) printed `L5H2`, B1's previous-token control, as "outside (content M1
  cannot express)" at TV(full) = TV(0) = 0.125, before the gate reran. Two rules: **a threshold
  that separates classes needs a planted arm at the realistic edge of each class** (an imperfect
  positional head, not only an exact one); and **a smoke test on real inputs prints no verdict**
  (run it with output to a file nobody reads, or on a planted input through the same path).
- 2026-10-14, Track B B0 (the other side: a rule that rejects a correct instrument): Blocked 43
  (a) made G4b an exact equality of rank-1 sets, nudged against linear, knowing a near-tie inside
  the linear error would fail it and leaving that rate "not derived". Over 18 steps it fired once,
  at 1 arm of 4,032 (margin 1.05e-4, linear error 1.4e-3, both of the arm's own projection), so a 3.5 h run ends in a waiver
  (Blocked 44). Rule: **an equality on ranks carries a tie clause sized by the error the same gate
  already measures, in one stated unit, written before the run**; a named failure mode left unbounded is a rule
  still open.
- 2026-10-11, Phase 10 LCo (caught by the calibration gate, before any real record): N0 failed at
  2.08 %, even on both sides, and no change to the statistic could fix it: the sign rule's own
  null rate is 2·2⁻ⁿ, 3.1 % with 6 readable passages, and 53 % of c3x's cells have 6. LC's N0 had
  passed (1.67 %) only because its floor removed about a quarter of the false labels under planted
  Exp noise, on the s scale; on the log scale the floor removes almost none. Rule: **a bar on
  false labels is checked against the label rule's own null rate at each cell's passage count,
  before any statistic is blamed**; here a full label now needs 7. Earlier rows' full labels on
  6-passage cells are parked with the skew audit (`handoff-10.md` "LCo done").
- 2026-10-11, Phase 10 LC (caught by the calibration gate, before any pass): F13's sign rule over
  passages (all same sign → a label) was run on a mean gap of a right-skewed quantity
  (surprisal). The smaller set's mean is the more skewed, so a zero-mean gap has a negative median
  and "all negative" fires about twice as often as "all positive": N0 gave 1.40 % lower against
  0.74 % higher, failing the 2 % bar. Residualising on position did not move it; a rank gap (a
  symmetric null) for the sign, the mean gap for the size, did (0.79 % / 0.88 %). Earlier rows
  that ran the same sign rule on mean gaps were not audited for this (parked, `handoff-10.md`
  "LC done"). Rule: **a sign rule takes its sign from a statistic whose null is symmetric; a
  mean difference of a skewed quantity between sets of unequal size is not one.** Same unit, a
  wrong assumption: the producer read `.logits` from `core.models.load_model`, which is the bare
  body; the runner refused at the first pass (no record written).
- 2026-10-10, Phase 10 OV1d (`/challenge-pr` on #184, finding 1): the matched-distance label
  interpolated `m` linearly along the far branch. Where `m` is convex in distance that line sits
  above the true curve, so a sign-blind `m(d)` on the run's own distances gives *merges* 7/7 at 4000
  L17–24; the rule had no null for its own matching. Taken by an amendment (distance-only curves
  beside every label, `status-10.md` §1.39). Rule: a matching or interpolating statistic is run once
  on a planted no-effect curve over the real design points before the rule freezes.
- 2026-10-05, Phase 10 R3: A0's "~94 % mask, learned residual from 2000–4000" (§1.1) was
  "confirmed" on a second sweep (§3.1). Both sweeps kept position 0 and one massive token per
  prompt in the unclustered population, and from step 4000 those two tokens carry the flip and
  the residual: out of the means, the late raw gap reverses (`status-10.md` §1.17). A replication
  that shares a confound cannot test it. Rule: before calling a population statistic confirmed,
  re-read it with the few highest-leverage tokens (the sink, massive tokens) out of the means.
- 2026-10-05, Phase 10 R5c: 5c's flip ("trained-specific in every model examined"), cited as
  motivating evidence for the v2 redesign, rested on random GPT-2 and ALBERT arms with no recorded
  run; neither `-random` entry could load through `run_1` before 2026-09-17 (`e191d77`). On the
  GPT-2 arm that now exists
  the raw flip is as large under random weights (all causal mask), and the trained-only part is
  position 0 (`status-10.md` §1.19). A control with no recorded run cannot be re-run, so its
  verdict was never checkable. Rule: a trained-vs-random contrast is quoted only with the random
  arm's run (model key, date, manifest); without one, it is a lead, not a result.
- 2026-10-05, Phase 10 R2: `design-10.md` froze F1's re-read rule as "negative iff median p ≤
  0.05 and the mean is negative" and stated §1.3's finding as "the 32–512 window". Applied to the
  published record itself, the rule gives negative from 32 to 54000: the window was a magnitude
  reading (−0.29 to −0.49 against −0.15 or smaller), so "does the row hold" was asked with a rule
  that could not reproduce the row on its own data. It surfaced only when c0 disagreed with the
  claim, after the run. Rule: before freezing a re-read rule, apply it to the published record
  and check it returns the published label (`status-10.md` §1.16).
- 2026-10-04, 1d unit 3, step 1 under option 4 (Blocked 19): the replacement gate (50
  Gaussians of trained clouds through (b) = `p_gauss` ∧ re-init rank) passed 0 of 50, but
  on the gating main arm it was also 0 of 50 **without** (b): no Gaussian held 3 stable
  points in a row (max 2), so the pass tests the plateau rule there, not (b); only the
  size-2 arm (29 → 0) tests (b). The option was written with the synthetic's 29 of 50
  in mind and no Gaussian of a trained cloud read first; it also costed the gate at
  "~1 min" before the batch, though its second term ranks against the batch's re-inits
  (found while fixing the design, before any run). Same rule as the next instance,
  applied to the replacement: **a gate placed to replace one that could not fail gets its
  own one-cloud read (event room, and the "without" arm) before it is chosen.**
- 2026-10-04, 1d unit 3, the real-input reader's step 1 (specificity on the step-0 inits):
  placed, reviewed (#138) and costed without looking at a step-0 cloud through the grid it
  would be read on. Step-0 tokens are nearly orthogonal (median cosine distance 1.006), so
  every merge falls in 2–3 of the 40 points of `r × median`: a 3-point plateau has room in
  0 of 56 clouds in L1–8, so "≤ 5 % of re-init clouds with a plateau" could not fail. The
  pilot the design's order row required showed it in 30 s (`z_G` at 1–4 of 40 points). Rule:
  **before a negative check's bound is placed, read one cloud of the reference set through
  the instrument and count how many of its points can carry the event; if few can, the
  bound tests the grid, not the rule.**
- 2026-10-04, 1d unit 3: the design's rule (b) read "more substantial clusters than the
  matched Gaussian at the same relative cut" as lumpier. On the multi-scale synthetic the
  Gaussian soon cuts into as many or more pieces (8–30) than the planted structure (3 or 10)
  once past the scales where it has none, so (b) could not have accepted a planted plateau
  at either scale. Caught by the
  first check before any real input, as it was built to do; the cost was a design fixed
  and reviewed (#129) with the tail never computed on a clustered cloud. Same rule as the
  2026-10-02 instance below: **a tail ("higher = lumpier") is computed on a known clustered
  cloud against its own Gaussian before a rule uses it.**
- 2026-10-02, 1d's position-keeping null, 11‴ form: the fix ("fit and draw on the
  un-normalised rows") was recommended on a synthetic whose rows all have similar norms.
  On trained Pythia, token 0's massive activation (~45× the median norm at L6–18) is then
  ~0.92 of every draw's noise, so trained L9–16 can never admit (0 of 56): a null that
  could not reject, on the cells it was built to read. The first real record showed it
  in seconds (per-draw maximum `excess` ~21 vs ~0.05). The same null passed its synthetic
  (0 / 10) and failed the real control (27–40 of 56 centred): the synthetic carried only
  the mechanism the null models. Rule: before recommending a change of space for a null,
  print the inputs' norm profile in that space on every checkpoint it will read; and a
  passed synthetic is a precondition, never evidence the real control will pass.
- 2026-10-01, 1d's position-keeping null (#127): its form was fixed, reviewed and given a
  pass/fail rule before anyone drew from it on data with a known answer. A synthetic opening
  showed that even the true positional mean, drawn as specified on unit rows, admits the
  opening in 7 of 10 seeds (the draw gives early tokens the pooled noise). The real run
  would have "failed the control" for a reason the rule could not tell apart from the
  mechanism. Rule: a null's form is frozen only after an oracle version of it passes a
  synthetic of the effect it is meant to absorb.
- 2026-10-01, 1d's identity-weights positive control (#125): the design put β = 16 and 64
  in the grid so the theory would have several clusters to recover, and kept one time grid
  (`t` ≤ 16) for every β, on the claim that the collapse time is "nearly free of β". The
  table cited for that stops at β = 5. The run's own (6.9) reference times were `inf` at
  16 and 64 and 21–24 at 8, so those trajectories could not move inside the grid, and the
  regime the control was built for was never reached. The numbers that showed it were
  computed and stored before the batch, and not read until the review (`/challenge-pr`
  on #125, finding 2). Rule: a time or sample grid shared across a parameter sweep is
  checked against the sweep's own reference scale at every value, before the batch.
- A0's first run: 400 permutation draws → largest possible merged e-value 10.01
  against a threshold of 20. It could not reject whatever the data said
  (§3.51.2).
- CLAIM-C: 8 prompts with ties → p cannot go below 0.0661 (§3.41).
- `core.evalues.combine` was a product and rejected 19.67 % under the null with
  dependent units (§3.51.2).
- Several registered nulls turned out invalid on construction: `73f566c`
  (CLAIM-B/P-I1), `a735c07` (P-ST1), `9510d8f` (P-I3), `98d168b` (F0).
- 2026-09-23: `handoff-10.md` §0.4 said Stages 1–5 re-run on all 20 prompts
  "for free" and, two lines later, that the point of Stage 0 was registering
  on prompts chosen blind. Now held out on 410m (`docs/PHASE_REVIEW.md`). The
  same PR then called the 12 "never seen"; `/challenge-pr` found `CLAIM-C` had
  already run them on 1.4b and gpt2-large (§3.46), so they are only partly blind.
  Rule: **name the confirmation set before new data lands, and list every run
  that has already touched it.** Status: 📋 until the guard (`PHASE_REVIEW.md`
  Parked 1) lands.
- 2026-09-24 (phase review session 9): the rule below reached the Phase 10
  runners, not the registered gates. `P-S1`'s gate defaults to 500 draws
  (too few for E ≥ 20), and its dry run said "the floor is attainable" because it
  tested p ≤ α = 0.05, which is E ≈ 2.2. `steering_sign.json` and
  `cross_head_association.json` use the same "clears α" test. Rule: a floor
  check compares against **E ≥ 20, i.e. p ≤ 1/1600**, not against α
  (`docs/PHASE_SYNTHESIS.md` §3.1).
- 2026-09-24 (Stage 1 step 1): `handoff-10.md` §1.1 called `ext_semantic` the
  project's "semantic instrument", and the threshold sweep's pre-stated verdict
  was built on a continuous cosine. On Pythia layer 0 the mutual pairs are a
  mixture: repeats of one token in a pile at cosine 1, the rest continuous and,
  through step 2000, below 0.32. So the 0.5 cut had nothing to act on early,
  and the all-pairs quantile cuts landed in the pile. The first write-up then
  overclaimed the other way ("says nothing about semantics") and misstated which
  cut drove each verdict. `/challenge-pr` on #89 caught both; the repeat /
  non-repeat split showed the remainder carries a signal. Rule: **before fixing
  a criterion on a statistic, histogram its input once**, on one run, and split
  a mixture before summarising it. A look at the distribution is not a look at
  the result.
- 2026-09-24 (Stage 1 step 2): the token-composition criterion was pre-stated
  on "non-repeat" tokens to drop lesson-6's cosine-1 pile, but "non-repeat"
  (no *earlier* copy) keeps first copies, which have twins *later* in the
  prompt. The criterion read "consistent" at 11 of 18 distinct checkpoints; on
  unique tokens it is "unclear" at all 18. Same rule as above, one level down: a confound
  defined by position in the sequence is not removed by a filter on order.
  Exclude on the symmetric property (copy count), not on "came first".
- 2026-09-24 (Stage 1 co-membership, #92): the pre-stated reading was
  Δ = lift(step) − lift(step 0), and the headline property scored co-members
  in the *trained* embedding. Step 0's clusters come from an unrelated random
  embedding, so their lift there is ~0 by construction; the Δ tracked the
  embedding converging, not the clusters. `/challenge-pr` caught it. Scored in
  each run's own embedding, step 0 is already +0.20, and the trained increment
  is +0.12, not +0.32. Rule: a baseline must be measured in a frame that could
  have shown the effect at that baseline.
- 2026-09-24 (§1.10, lexical vs contextual): the pre-stated control held
  embedding similarity to within a decile and read a positive "class beyond
  embedding" as not lexical. At trained layer 0, where the partition is built
  from the embedding, the same control read +0.18, as large as at depth. At 40
  bins it read +0.03, and the trained depth effect dropped from +0.15 to
  +0.04–0.07. Caught before the write-up, by looking at the L0 row. Rule: a
  control that claims to remove X needs a positive control, a place where the
  effect is X by construction. Run the reading there first. `/challenge-pr` on
  #93 then built the matched version (a kNN lexical cluster at the same layer:
  +0.21 under deciles) and found the carry table averaged 7 prompts in one
  column against 8 in the other (a "17 %" that was 5 %). A contrast between
  two groups is taken over the units that have both. The fix itself repeated
  it one level down (#94's review): the class-only reference returned None for
  small classes, so it averaged over fewer tokens than the value beside it
  (`homer_iliad` L24: 1 of 190). A test with 40 bins over a 40-member pool
  could not fail.
- 2026-09-25: Phase 10 §3's reproducibility floor (ARI p5 0.347) was pooled
  over 8 prompts and quoted for five days as the partition's floor. It was
  almost all one prompt, `repeated_tokens` (`status-1d.md` "Float-noise drift"). A
  tail percentile over pooled units reports the worst unit as the whole
  battery. Break a floor or tail down by prompt before quoting it.
- 2026-09-26 (#104, 1d merge tree, first version): "splits almost absent,
  merges at L0→L2" was produced by the instrument twice over. The
  longest-lived plateau at layers >= 2 is one cluster with 91–96 % of
  tokens plus outliers, and a Jaccard >= 0.1 link cannot register a piece
  leaving a large cluster (1/460), so every split it could have seen was
  a birth; the L0→L2 "merges" were the pick jumping from token identity to
  the blob. The PR's own 101-token test encoded the blindness (a straggler
  labelled "birth") and passed. `/challenge-pr` accepted the claim; a
  second read of the saved labels' cluster sizes caught it. Rule: before
  reporting counts of an event type, **print the sizes of the units the
  counts are over**, and build one fixture where the event must occur
  (here, a 4-token piece leaving 60) to check the instrument can see it.
- 2026-09-26 (1d link null, #105): #104's revised headlines, "merges
  outnumber splits at L0–L7" and "tangles are the most common change",
  were reported before any null and did not hold up against one
  (`status-1d.md` "The link counts against a size-preserving null…").
  The first write-up of #105 then overclaimed twice. It called beating an
  independent null "persistence survives", when neighbouring layers carry
  over by construction. It called the merge excess "caused by" the falling
  cluster count, when the null's event mix differs from the real one (292
  births vs 48) and only failed to separate the two. `/challenge-pr` caught
  both. Rule: **no depth pattern is reported before its null has run, and
  a null that anything with carry-over beats supports no positive claim.**
- 2026-09-26 (1d Gaussian null): three cases in one unit. (a) A matched-covariance
  Gaussian cannot make duplicate vectors, so any tokenised text beats it.
  The untrained model beat it harder than the trained one, which was a
  sign of token identity, not of structure. Deduplicating strings removed all of step 0's
  excess (`status-1d.md` "Matched-covariance Gaussian null"). (b) The
  module's docstring called the plug-in covariance's bias "conservative",
  reasoned but not measured. A calibration run (the null applied to its own
  Gaussian draws) found `ci2`'s lower tail firing 25 % in the centred
  frames, not 2.5 %. (c) The deduped results were then read against that
  calibration, which had run on all tokens pooled over 5 layers. It was on
  different inputs, and it fires 35 of 56 at L17–24. That hid a late 2-means excess and
  produced a wrong "nothing global" headline (`/challenge-pr` on #106).
  `gaussian_null_report.py` now refuses a calibration on other inputs.
  Rule: **a new null gets a calibration run on data where it is true, on
  the same inputs and bands as the result it will be read against, before
  any real result is read, and a negative control
  (here step 0) that should not beat it.**
- 2026-09-30, the tests themselves: mutation testing of `core/evalues.py`
  (the e-value core) killed 303 of 413 mutants on its first run (#117; the
  current count is in `STATE.md`). The test of the helper
  `simulate_type_i_error` asserted only `rate <= alpha`, so a helper that
  never rejects passed it; three mutants did exactly that.
  `EProcess.from_record` could ignore the stored alpha and kappa, and
  `next_p_needed` the evidence already accumulated, with every test green.
  The same pattern one level up: a check that cannot fail is not a check.
  Fixed by known-answer rates (`tests/test_core_evalues_contract.py`). #117
  pinned them only on the helper, which re-derives the calibrator in numpy.
  After `/challenge-pr` on #117 they are pinned through `EProcess` and
  `average_p`, the code that scores. #117 also said tier 0's ledger replay
  is built on `from_record`. It is not: `core/adjudication.py` rebuilds
  through `EProcess` + `add`, and no production code calls `from_record`.
- 2026-09-30, a kill by chance: `test_the_simulations_are_seeded` compared
  two rates of 2000 booleans. An unseeded helper matches itself about 4 % of
  the time, and in one run it survived. A mutation run is stochastic wherever
  a test is. Fixed with five seeds at alpha 0.5; two consecutive runs now
  give identical states. Rule: **a test that kills a mutant only most of
  the time is a flaky test, and gets fixed like one.**
- 2026-09-30, #121 (design only, caught before code): 1d's per-group test
  named hdbscan's `cluster_persistence_`, which divides by the largest λ in
  the whole tree. Real layers have far tighter nearest neighbours than their
  Gaussian null, so every real group would be scored down against null groups
  that are not: a test biased toward "nothing beats the null". The planned
  synthetic check (one planted group) could not have shown it, since that
  group sets the maximum itself. `/challenge-pr` found it; a planted pair
  confirmed it (0.75 alone, 0.012 beside a tighter group). Rule: **read how a
  library normalises a statistic before testing it against a null, and the
  synthetic check must include a second, unrelated structure.**
- 2026-10-01, `admit.py`: that rule's check paid off at once. With the second
  structure added, the looser group's `S_C` still moved (3.6 %), because
  hdbscan's tree orders *tied* edges by processing order, and with mutual
  reachability ties are the rule. The project had read hdbscan's labels as a
  function of the geometry since Phase 1; on deduped v1 tokens ~40 % of its
  groups exist only through tie order (`status-1d.md` "Admission"). Rule: **a
  library's output is a function of its input only where the input has no
  ties; check how ties are broken before scoring anything it builds.**
- 2026-10-01, `position_check.py` (#123): "about half of trained groups are
  runs of nearby tokens" came from a per-group significance flag (`p_near` ≤
  0.05), and that flag fires on slight tilts in large groups. Only 1–14 % of
  the flagged admitted groups were mostly near pairs. `/challenge-pr` caught
  it. Separately, the cut M = 32 was chosen on the step-0 control, so "the
  control passes at 32" held by construction. Rules: **a share of groups
  passing a test is not a share of groups that have the property; report an
  effect size beside it. A control used to tune a choice has not tested that
  choice.**
- 2026-10-01, the M = 32 cut on the long prompts: that rule's test, run with its pass rule
  committed first, failed. Step 0 admitted again at length, and the groups it admitted held
  position 32, the first token the cut kept. M = 8 on v1 had already shown the opening moving
  with the cut, and 32 was still read as "removes it" because at v1 length nothing was left to
  admit. Rule: **when an effect is anchored to a boundary the fix defines (the first kept
  token), moving the boundary moves the effect; check at the new boundary, on data the fix
  was not tuned on, before calling it removed.** (The first write-up then overstated the
  other way, "whatever M is"; the effect also weakens with M, `/challenge-pr` on #126.)
- 2026-10-02 (#129, unit 0 design, caught by `/challenge-pr` before any run): unit 2's
  fallback to the 10 real inits kept three "rank p ≤ 0.05" rules, whose floor at N = 10 is
  1/11 = 0.091. Every cell would have read "not learned". The same design compared raw
  `S_C / |C|` (units of 1 / distance) between trained and random-init clouds, so it would
  have measured tightness, not groups. Rule unchanged: **compute the floor of every rule
  under every fallback the design names**, and before comparing a statistic across
  models, write down its units.
- 2026-10-02 (#130, unit 1, move the text; caught by `/challenge-pr`): "moves" was "best
  Jaccard ≥ the group's own subsample floor J0", and a group could be stable (median ≥ 0.5)
  with J0 = 0, which no match can fail: 336 of step 0's 412 "moves" were such groups. The
  author then explained the inflated step-0 share with a story (the preamble barely moves
  the states, median cosine ≥ 0.96, so "moves" is the default) and wrote it into STATE and
  the PR as the main caveat. With the floor fixed, step 0 moves 0.08–0.28 by band against
  trained 0.74–0.95, at equal cosine. Rules: **a rule that compares against a data-driven
  threshold has a test for the threshold's degenerate value (0, 1, empty)**, and **a number
  that surprises gets its producer checked before it gets an explanation**. Same unit,
  frozen designed-prompt rule 1 measured purity over labelled members only, so step 0's
  ~20-token opening group, holding the three early "teacher" names, counted as 13 entity
  content groups: a purity rule names its denominator.
- 2026-10-02 (#132's answer, retracted by `/challenge-pr` on #133): "the replicating groups
  are tighter in position than chance, so they are not simply the embedding's classes". The
  embedding has no position, but text does: groups carried unchanged from L0 are tighter
  than chance too (median spread percentile 0.23). The test could not have told the two apart,
  and nobody ran it on a known embedding class first. Rule: **before reading a statistic as
  evidence against X, compute it on a case known to be X**.
- 2026-10-04 (#134's pinning test, found while re-running unit 3): `TestOnAKnownClusteredCloud`
  asserted "(b)'s count tail rejects both planted scales" with 10 Gaussian draws, so the
  smallest rank p was 1/11 = 0.09 > α: no tail could have accepted anything, and the test
  pinned the floor, not the direction. At 20 draws the count tail accepts the fine scale (where
  the Gaussian has no cluster) and rejects only the coarse one. Rule: **a test that asserts a
  rejection asserts first that acceptance was attainable** (`1/(N+1) <= ALPHA`).
- 2026-10-04 (unit 3, three fails in one day): the synthetic's spreads were placed "so each
  planted plateau spans ≥ 4 grid points" from construction distances, and `MIN_RUN` = 3 was
  set beside it; nobody measured how many cuts actually reproduce each planted partition.
  After the opening it is 3–4, so every rule since sat at the grid's resolution and a seed
  passed or failed on where grid points fell (seeds 2–11: 7 of 10). Rule: **a positive
  control's margin is measured in the instrument's own units (here, grid points over which
  the cut equals the planted partition) across seeds, before a run-length bar is placed**.
- 2026-10-07 (1e U2, #158): the frozen rule's token-shuffle null and its `Xt` "mean move out"
  were written as the control for "any update component common to all tokens", but neither
  can see one: a shared vector's tangent projections track the field's mean term, so a pure
  shift reads X = ±0.03–0.18, hundreds of null sds out. #158's headline (ascends 8–256,
  "repulsive" descents) rested on it. The tests checked only that a field step reads ±1
  (sensitivity), never that an unrelated move reads 0. Found by `/challenge-pr`; its own
  fix (the unit-frame mean out) was also unspecific (ascends at step 0 everywhere), caught by
  reading it at init. Rule: **every reading gets a specificity test (a move unrelated to the
  quantity reads ≈ 0) beside its sensitivity test, and a proposed control is first read at
  init, where the answer is known**.
- 2026-10-08 (1e U1): the rule asked "what are the 2–4 wells" (labels (2) and (4), c3x purity)
  from a probe the design itself said was on the wrong frame. In β's frame at β 1.6–5.6 the
  field has **one** well in every trained band (and its Gaussian too), so (2) reads `Xw = 0`,
  which the sign rule calls "mixed", indistinguishable from a real tie, and (4) and the purity
  are not read. One mean shift per step in the right frame (seconds) would have shown it before
  the rule was written. Also the rule asked β-robustness of a label whose null was drawn at one
  β only (caught after the first check, before any reading). Rule: **before a rule labels an
  object (wells, groups), check in the rule's own frame and parameters that the object exists,
  and give "the null and the cloud agree exactly" its own label, not "mixed"**. Same unit
  (`/challenge-pr` on #164, finding 2): the matched Gaussian, put on the sphere after drawing,
  scores a structureless cloud `Xe` up to +0.10 in trained cells, half the late raw value; the
  previous instance's rule (a specificity test) was not applied to the new null. Rule unchanged,
  applied: a structureless cloud reading ≈ 0 is now a test.
- 2026-10-09, 1e (b) and U3 at β 10 (`/challenge-pr` on #167, findings 1–2): `Xw` and `Xp` subtract
  a matched Gaussian's log well count or log persistence, which is 0 wherever the Gaussian has one
  well. That held in 2,504 of 3,128 and 336 of 408 cells, so "fewer" or "shallower" was nearly
  impossible, and the first write-up read "shallower in none" as a finding. The step-0 rule compares
  signs, so a stage that doubles a value already positive at init reads "not learned", while L20
  read "learned" only because half its passages sat at the floor at init. Rules: **count the cells
  where the null sits at its floor before reading a signed difference against it; and where step
  0 carries a sign, read the paired difference to init beside the label.**
- 2026-10-09, Phase 10 R9 / R6f: the random-drop reference matched c3x's drop count per record,
  so in the 72 records c3x empties every draw had to drop the same groups (185 of 382 drops).
  The 3 cells every draw changed were c3x's own changes, and the first write-up read them as
  labels unstable to the set's edges (`status-10.md` §1.32; `/challenge-pr` on #174). Rule:
  **before reading a reference, count what it holds fixed by construction (here: records where
  the matched count is all of them), and set the cells it forces apart.**
- 2026-10-15, A1b (`/challenge-pr` on #206): the note written before the output said "a drift can only
  add to `T_proj`", from the gate's one planted drift (sustained, toward a target). In the real
  stream removing the shared part raised `T_proj` in 19 cells. The same unit read 1e's question
  off (6.9), a model with one cluster by construction, while the design's own causal table
  already put the doubling β inside the measured range. Rule: **a sign or bound shown on one
  planted case is that case's; before it goes into a reading, check it on the data it will be
  read beside (here one line: `T_proj_c > T_proj`).**
- 2026-12-05 (B7′ (c) unit 1): B7's prompt bootstrap (2000 percentile draws over the 7 prompts),
  carried to a new statistic, a stratified class contrast, read a difference in 0.11–0.14 of
  readings under type-blind planted labels, against a nominal 0.05. The gate's GN arm caught it
  before the read. The design's pre-named reserve, a delete-one-prompt jackknife with t₆, gave
  0.039–0.051. B7's and B7′'s own cell intervals use the same bootstrap, but their gates measured
  those statistics' false rates (G7, G13: 0 of 1380), so no reading moves. Rule: **an interval
  over the 7 prompts is gated on the statistic it bounds; with 7 clusters, a percentile bootstrap
  is not assumed to hold its level.**

**The rule now.** Compute the **attainable floor** (best possible p / max e)
of a design before running it, and print it on every record
(`max_attainable_E`). Status: ✅ in the runners since §3.51; for new designs, ✅ in part:
`tools/design_preflight.py` (2026-10-20) takes a statistic's values on its nulls, the per-unit
trained population at one step off the scored grid and a planted control at dose 0 and three
doses. It reports the floor and the detection curve, read at the p one factor needs for E ≥ 1/α
unless the design names its own level. It refuses on five of this lesson's shapes: a band
nearly everything leaves, a control at its ceiling or reading an effect unplanted, a dose not
past the null's mean, a floor below 1/α, and a largest dose seen < 80 %. Its tests replay B2's
band, A2's control, B2's re-gate dose and `P-S1`'s 500 draws, and A3 unit 2's *shape* (not its
cause). ⚠️ It does not check the others: calibration noise shaped unlike the data (A3 unit 2),
a floor checked at its own level (A3 unit 2c), a bound shown on one planted case (B2a), a
comparator's bias (E1m, E1p) (`/challenge-pr` on #242, finding 3). 📋 "A design cites its
report before it freezes" is a `CLAUDE.md` rule, so the user's (STATE Blocked 80).

- 2026-10-09 (E1m, `/challenge-pr` on #177): a comparator built to give "a pull towards near tokens
  scores 0" was never shown to do so. Its test planted a nearest-8 pull and asserted |X| < 0.15,
  ten times the headline cells' size; the planted X was +0.14 (and +0.24 for a pull towards the
  cloud's mean). The pairing matched similarity to 0.005 and still was not a null: tokens at equal
  similarity to i are not in the same direction from i. Found by the reviewer, after the run and
  the PR text had called the cells "membership". Rule: **a comparator's rule lists its planted
  null and the size of its bias (not a bound) before the run, and no label is worded as the effect
  until a pseudo-group or placebo of the same pairing has been scored.**
- 2026-10-09 (E1p, Blocked 31 (b)): the pseudo-group placebo that #177's write-up recommended as
  "the only way the pairing's labels can be read as membership" was itself never calibrated. Built
  on the planted clouds first, it scored group-blind pulls +0.15 to +0.51 (and +0.02 to +0.09 when
  the group is a density blob): a nearest-neighbour ball sits off its cloud's centre where a group
  need not. The user had picked it on that recommendation; it was replaced (the user's call) by a
  projection null before any real move was scored. In the projection's own tests, a full-view pull
  scored in the causal view gave +0.14 to +0.33, which is a wrong planted null for that view, not a
  bias in the instrument. Rule: **a null proposed to the user is first run on planted geometry (at
  least two shapes, each view's own pull) and its planted bias quoted beside the recommendation.**
  Then the projection's own calibration repeated the mistake one level down: both planted shapes
  had 2–5 % of fellow similarities above every non-member, while real c3x groups are tighter than
  their nearest non-members in 95–98 %. In that geometry the projection leaks (`X_p` up to +0.14),
  and the write-up had read E1m's cells as "the group-blind part" and an L1–8 push as surviving
  (`/challenge-pr` on #178, finding 1). Rule: **measure the real data's statistic that drives the
  bias (here: fellows above every non-member) and plant at least one shape that matches it.**
- 2026-10-10 (F13): three placed choices in the rule could not work on the real clouds, each
  found by a refusal before any statistic was read. (1) F15's primary `L_def` = 1: the scale check
  read every token's nearest-predecessor distance, repeats included, but the statistic reads the
  kept (unique) tokens, and at c = 2 all 213 of them are strong centres at L0–1, leaving nothing
  to cover. (2) A per-record 3-SE check on the null's mean, and then a 1 % pooled share: at
  ~56k records the first refuses ~150 correct ones by chance, the second ~5 of 252 cells. (3) Its
  SE floor of 1e-12: where the exact mean is 0.006, 200 draws are all 0 (sd 0) and a correct null
  reads z ≈ −6e9. Rule: **a scale check reads the population the statistic reads, and a check run
  many times sets its bar from its own false-refusal rate (a binomial quantile), with a floor
  for counts whose draws can all be zero.**
- 2026-10-10 (F13r): the rule froze "survives frequency" on `S_c` inside lf-tercile strata
  without a planted no-effect case, the OV1d rule above. The tests ran one after the freeze: with
  centres in the rarest 8 % and log ρ = lf alone, the strata gave −0.91 (negative in 20 of 20 draws)
  and would have read **survives**. Amended before any record was read (a linear `S_c~x` must
  agree). Rule: **the planted no-effect case for a matching statistic includes the covariate's
  tail (the matched set concentrated in one extreme), and runs before the rule is committed.**
- 2026-10-14 (B0, G4b): the gate's structured null (another prompt's loss gradient, ranked among
  32 random directions) assumed an unrelated on-distribution direction ranks like a random one.
  At 143000 it ranks first 17 times in 224 (bound 12), and the gradients alone give the same 17:
  loss gradients share a direction across prompts (mean |cos| 0.031 against 0.025). The arm
  measured the model, not the harness; it had no planted case of "a correct harness on aligned
  directions". Rule: **a null meant to test an instrument is checked against what the
  instrument's own linear theory predicts for that null before it is given a pass bar.**
- 2026-10-14 (A1a, G3): the design set 5 % on the recovered step for planted steps up to h = 0.5
  without computing the estimator's own bias: the tangent part of a retracted step is
  `V/√(1+|V|²)`, 6.4 % low on the largest. The second-order term was knowable from one line
  of algebra; the gate found it instead (`trackA_force/status-A.md` "A1a's gate"). The same
  instance as B0's G4b, one order up. Rule: **a recovery bar is set after the estimator's
  leading bias at the planted range is computed, and is quoted beside the bar.**
- 2026-10-15 (A1a, G2s, Blocked 47 (d)): a bar (|T_c| ≤ 0.1 T) was put on the shared-drift arm
  without asking what the drift does to the cloud over 23 steps. Held toward one direction, it
  collapses the cloud onto that direction, where the field points too, so the "null" becomes a
  planted collapse (first step 0.01 of h, last 0.80–0.99); 38 of 42 cells failed. A look at the
  arm's own trajectory (its mean cosine per step) would have shown it before the bar was set.
  Rule: **a planted null is checked to stay a null over its whole trajectory (the statistic
  per step, not only its sum) before it gets a bar.**
- 2026-10-15 (B2a, unit 1's gate): two planted arms were written without simulating them. G1
  ran the paper's own map to put tokens near a planted repulsive plane, but at the design's ν = 2
  the plane's `|b| = 0.1` is below the kernel's 0.7 (the paper's selection rule, read in the same
  scan), so the map moved tokens off it; at ν = 8 they collapsed and D\* = 0 was the right
  answer. G3 used isotropic tokens, whose attention at β = 4 is near uniform, so D = 0 passes on
  its TV clause and "none" was not reachable. Both were caught before any real token was read
  (a 20-line scratch run; the first G1 run) and rebuilt (`design-B2a.md` "Unit 1's gate, as
  built"). The same instance as A1a's G2s. Rule: **each planted arm is run once on a scratch
  slice, and its configuration checked to be the one the arm names, before the gate's table
  freezes.**
- 2026-10-16 (B2a unit 3, Blocked 53 (a)): Claude's recommendation placed a selection bar (a step
  is read where any head's U₂ share is above twice random) on a statistic whose value at 143000
  was already in hand: `L5H2` 5.3×, `L18H1` 29× (unit 2's own table). The bar was met there, where
  the rule had read no circle, so it could not tell "the premise holds" from "noise in one of 14
  heads"; it selected 7 of 18 steps, mostly at 2.0–3.5× in one head. Cost: about 35 GPU minutes
  that a bar set from the known values would have spent the same way or not at all; no verdict is
  wrong. Worse, `/challenge-pr` on #210 found the bar's "random" was the mean share D/d while the
  statistic is a median, whose Haar value is 0.69 × D/d (D = 2), so the 11 skipped steps were
  called "at chance" on the wrong baseline, and unit 2's "below random in 11 of 12" with them; step
  0 (random weights) read 0.79 and would have shown it. The rule was then run at all 18 steps
  (61 GPU min). Rule: **a bar placed on a statistic is checked against the values already recorded
  for it (does it pass where the answer is known to be negative?), and its chance level is the
  statistic's own under the null (simulated or read off step 0), not a formula for a different
  summary, before it goes to the user.**
- 2026-10-18 (B3 unit 1, Blocked 66): a design frozen after one `/challenge-pr` round failed its
  own gate on three things a type-score table would have shown before the freeze: the four
  "induction members" do not share an offset (two at 0, two at +1) and `L12H5` is not an induction
  head on 7d's probe at all (peak 0.011); R2's "bottom decile of its step" is met at step 2 by
  init structure; and C3′'s null (Claude's choice, a pool head per step, re-centred on each fake)
  was not exchangeable with the fakes (6 % false pass). Cost: one unit's gate run (about 6 min)
  and a decision round; no member α read. Rule: **before a design that names a head type freezes,
  tabulate each member's type score at every candidate offset; and a null built from "nearest"
  pools is gated with fakes drawn from the same fixed pool as the null, with the tested head kept
  in that pool, so the fake is exchangeable with it** (`/challenge-pr` on #224: leaving it out
  gave 3.0 % and 5.5 % false passes).
- 2026-10-18 (B3 unit 1b, #225): following that rule literally, G2 gave each C3′ fake the *member's*
  pool. The read gives the member a pool built around the member, so the gate tested a different
  construction from the one it gates. G2 recorded 0.5 % on 200 fakes. With each fake's pool built
  as the member's, 2,000 fakes give 1.5 %, still under the 2 % cap (`/challenge-pr` on #225, finding
  1). Also, a fake's R1 and R2 pool (its whole layer) held the real member. Cost: one fix round; no
  reading changed. Rule: **G2 calls the read's own pool builder on each fake (one function for
  both), and a false-pass rate near its cap is quoted from enough fakes to separate the two (200
  cannot tell 0.5 % from 1.5 %).**
- 2026-10-19 (A3 unit 3, #235): E11, "the simulator's final cluster count", was constant by
  theorem. With V = Id the causal dynamics end in one cluster from almost every start (Theorem
  4.1 of 2411.04990, read into `docs/readings/2411.04990.md` long before), so a final count is 1
  at any long horizon. Claude placed t = 200 (A1a's `T_MAX`, 30–80× A1a's t*) and blamed the
  horizon at first; `/challenge-pr` found the theorem. The count was 1 in all 126 cells, and 95
  GPU minutes went on a row that could not move. Its one signal (clouds stay split longer
  from 8000) was already in A1a's t* records. Rule: **before a row freezes, ask what the
  repo's own theorems say its value is in the limit; a statistic fixed by a theorem is not a
  row. Also, a quick slice that already shows the final value (the `--quick` cell read 1 from
  t = 20) stops the batch.**
- 2026-10-20 (A3 unit 5): #236's review re-worded E6 as "the step where the model's loss passes each
  predictor's own", and Claude adopted it on a check run on the same 2M tables (48 and 55 of 64
  blocks). That check could not reject the other reading, that the minimum belongs to the model's
  trajectory and not to the table. Blocked 74 (a)'s recount (a bigram 1.24 nats sharper) kept the
  minimum at 256 while the crossing moved to 512 (a match in 7 of 64 blocks), so the wording went
  into the card and was corrected one unit later. Cost: a correction line; no reading changed.
  Rule: **an explanation of where a statistic lands is checked against a variant that moves the
  proposed cause (here the table's quality) before it goes into the card; a check on the inputs it
  was built from is a description.**
- 2026-10-21 (S2's design, before any code): the controls were matched to each arm in edit size
  ‖K′ − K‖ only. A projection arm (K → sym K) shrinks the head to ≈ 0.71 ‖K‖, while an added random
  edit of the same size grows it to ≈ 1.2 ‖K‖, so arm and controls differed in output gain on all
  384 heads, in one direction. The planted null was a 41st control draw, exchangeable with the 40
  by construction, so it could not catch that. Also, λ → Re λ "keeps the radial part" only in a
  non-orthogonal eigenbasis, and on 410m at 512 it edits a head by 1.6× its own size. `/challenge-pr`
  on #246 found all three by loading 15 real heads. Cost: a design revision before the freeze; no
  run. Rule: **match a control to the arm on every norm the readout can feel (here the edit and
  the edited head), and make the planted null an arm-shaped edit that removes nothing specific
  (here the gain change alone). A null drawn from the control distribution only tests the
  labeller. Before a design names an edit's size, measure it on a few real units.**
- 2026-10-21 (S2 unit 1, the preflight): the first input gave `tools/design_preflight.py` the base
  model's 7 per-prompt violation counts (7–10) as `trained`, against a null of 7-prompt sums
  (30–60), so its band check refused arm b on a scale mismatch. Caught reading the refusal's band
  before writing it up; re-run offline on the records (`s2.py preflight-tool`). Arm a's refusal
  survived on the right scale and is real (base 59 outside its controls' [31, 39]). The same run
  showed both arms move the stream further than all 40 controls at 8000: as frozen, the
  displacement guard would have left R1 and R2 unread at every cell, found here before any scored
  step, which is the preflight's job (Blocked 87). Rule: **every population given to the
  preflight is on the statistic's own scale (the same sum, the same units) as its null.**
- 2026-10-22 (S2 unit 3, R3): the pairs "in S" were selected at a Haar plane's 99th-percentile
  share in R¹⁰²⁴. That was the wrong null, not only an unchecked one: a pair's plane lies in its
  head's 64-dim write space, which overlaps S, and a random plane there sits as high as the pairs
  (`/challenge-pr` on #249). So the rule took 37–69 % of the model's pairs, bR (as many of each
  head's *other* pairs) could not match the count, and the code degraded to fewer pairs instead of
  refusing; R3 was refused after review. The preflight ran on V, the reading's statistic, not on
  the selection that defines the arm. Second, R3 asked whether S's pairs carry what R1 and R2 read,
  and was run after R1 and R2 read nothing under arm b. Rule: **a selection's null is drawn from
  the space the selected objects already live in, it is run on the real population before the
  freeze, and its selected fraction is stated in the design; a control that cannot match its arm
  refuses; a reading conditional on an earlier effect is re-scoped when that effect is not shown.**
- 2026-10-22 (S2's close-out, `/challenge-pr` on #251, finding 3): the close-out dropped three R3
  variants because "a subset has no effect to carry" (arm b on every pair was as its controls in
  unit 2). The same reason held before unit 4, and Blocked 90's recommended (a) said so; unit 4
  ran by the user's (b) and read as predicted (as its controls in all 9 cells): one unit spent. The
  rule above stood. What it lacked was a place to bind: S2's design wrote Q3 unconditionally, so
  every re-scope of it was a separate decision. Rule: **a design states, at the freeze, which
  readings are conditional on which earlier ones, and what "not shown" upstream does to them**.
- 2026-10-22 (C2 unit 3, the anisotropy control): Blocked 95 (a), recommended by Claude and taken
  before any centred number, labels "mostly removed" when the centred plateau is below half the
  uncentred one, with both counts taken at D2's relative tolerance 1e-3. But centring compresses
  E₁'s range (a centred cloud's mean cosine is near 0), so the same change is a smaller relative
  drop, and the ratio is the tolerance's as much as the data's: 0.90 at 1e-4, 0.35 at 1e-3, 0 at
  1e-2 (labels "moved", "mostly removed", "removed"). The preflight had the populations to show
  this (step 7000's per-unit drops), but its table was read at 1e-3 only. The finding that holds
  at every tolerance (at 512 the centred count is 4–11 against 56–60; its date is 1000) came from
  the sensitivity rows, which the design kept beside. `/challenge-pr` on #255 then measured the
  scale directly (the centred per-transition change is about 30× smaller) and found that the
  preflight had no positive control for the ratio: plant B was read on the centred count only, so
  no plant had a known ratio of 1. Rule: **a label that compares two statistics is given, in the
  preflight, a plant read on both whose true ratio is known (1 for a change both should see), and
  their per-unit scales are stated before the freeze; a size condition reads a scale-free quantity
  or a tolerance matched to each statistic's own spread**.
- 2026-10-22 (C2 unit 3s, caught by the gate, before any seed record): the rule above did its job
  and showed its own second half was not enough. 96 (b)'s tolerance "matched to the centred
  statistic's own spread" (the median per-unit change, 2.81e-5) failed the plant read on both
  counts: plant B turned 2–5× more units centred than uncentred. A sweep from 1e-5 to 1e-3 found
  no tolerance that reads plant B alike at more than one dose, because the two counts' dose
  responses have different slopes. Matching spread, null rate or one plant dose gave step 7000
  ratios of 1.0, 0.93 and 0.44. The rule became dates only, each on its own count's plateau, at
  four arms (Blocked 97 (a), the user's). Rule: **two counts are comparable in size only if one
  tolerance reads a planted change alike through both at two or more doses; if none does, read
  each count on its own scale (a date, a half-rise), and give the matching criteria as arms, not
  one choice**.
- 2026-10-22 (C2 unit 3b, caught before any record, twice): 92 (iii)'s rule, frozen at unit 0,
  read "the same step on all three sizes" as "step-locked" and "earlier on the higher-LR sizes"
  as "dose-ordered". Computing each hypothesis's prediction on Pythia's grid showed they overlap:
  a break that waits for a cumulative LR dose moves 70m's crossing from 410m's (128, 512] to
  (70, 280], which the grid reads as 128, 256 or 512, and every date step-locked predicts,
  cumulative predicts too. The rule was re-cut as the schedules consistent with each date
  (Blocked 99 (a)). Then unit 3s's gate, moved to 70m unchanged, refused every arm: its plant was
  sized in token norms, and 70m's layers move about 5× more than 410m's, so the plant was small
  against them (Blocked 100 (a): the dose set where the reference count sees it). Rule: **a rule
  that labels outcomes by hypothesis is frozen with each hypothesis's predicted outcomes on the
  real grid (a check script), and an outcome two hypotheses both predict is labelled with both;
  a plant moved to a new model is sized against that model's own per-unit scale, not carried
  over in absolute units**.
- 2026-10-24 (C5 unit 2, caught by the gate, before any scored record): "a few coordinates hold
  half a fall in ‖m‖²" was frozen as an absolute bar, k½ ≤ 16 of 1024, on the *net* fall. The
  pure tests built their spread fall as a scaling, every coordinate falling, so they passed. Real
  falls at step 7000 turned to random bases read "few" at 0.65: coordinates move both ways, the
  net is small against them, and about 11 coordinates hold half of it in any basis. The
  rotation-relative reading beside it passed both sides (Blocked 106). Rule: **a concentration
  statistic on a signed sum is gated on the real vectors turned to random bases before its bar
  is chosen; a pure test's "spread" case must have mixed signs, as the data does**.
- 2026-10-25 (B7′ unit 1, caught by the code tests before the gate, and by the gate): the design's
  confound arm G10 (b) had to make B7's instrument read "depth-local" over a plant that put the
  sink in 2 prompts of 7, but the interval is a bootstrap over prompts: (5/7)^7 = 9.5 % of draws
  hold neither, so the 2.5 % bound sits at 0 whatever the sink does. A second arm, G11, required
  "frozen across depth" with a sub-threshold key confined to layers 7–20, and the two cannot both
  hold. Both were written and reviewed (#278) as text; neither reviewer computed what the plant
  gives under the instrument's own resampling. Rule: **before a design freezes, each planted arm's
  pass condition is checked against the instrument's resampling unit (here prompts): count the
  draws that miss the planted structure, and keep any added nuisance out of an arm whose
  condition has no noise to absorb it**. Same unit, found by #279's /challenge-pr: three arms
  whose condition is "rerouting with the drop" (G10 (c), G13, G14 (c)) would mostly have passed
  without the drop, since the instrument reads "rerouting" there anyway, and the write-up listed
  them as evidence for the rule. Rule: **an arm that passes with the treatment records its rate
  without it beside; an arm with no such contrast is a plant check, not a test of the rule**. And
  Blocked 115 shipped with 114's option text pasted on its end (two "Recommended" lines on one
  decision): **re-read the Blocked row you write as the user will, end to end**.
- 2026-11-07 (prompt library U2, found by `/challenge-pr` on #322): T5 U2's synthetic gate
  ("planted 0.15 spreads ≥ 90 %, flat ≤ 5 %, at s from the real spread") cannot fail at any noise
  level its own s reaches. The plant sits at its floor for the last 15 of 53 steps, so with the
  plateau noise small against 0.15 a planted draw misses only when the first step's noise falls
  below the plateau's minimum, about 1 in 16, whatever s is (`l2.synthetic`: 0.945 planted, 0.0
  flat at s 0.019, 0.1, 0.3, 0.6, k 1024). U2's 94.5 % at 7 prompts was the same constant. The gate
  checks where the bar sits (its beside rows: plant 0.10 → 0 %, 0.20 → 100 %), not noise. Rule:
  **a gate whose pass rate is set "from the data's own spread" is first run at several spreads; if
  the rate does not move, it is a check of the rule's arithmetic, and is named so**.
- 2026-11-08 (S4 U1): `design-S4.md` fixed the toys' dating window at steps 525, 1050 and 2100
  (Pythia's 1000–4000 scaled by run length) and froze it, and the gate's steps were derived from
  induction's date under that window. On the released toys, induction forms at about 9,000–22,000
  on R2 and R3 and never on R4–R6, so the window lies before it on every arm; the frozen rule
  dated induction at step 1 and the gate ran at steps 1 and 2. And the released depth-3 to depth-6
  runs get worse on held-out text from about step 2100 (to 7.0–9.0 nats), which no one had checked
  before building an arm on them. Both were readable before the freeze: one checkpoint's induction
  curve and held-out loss per arm, minutes of GPU and no V. The "Worth challenging" line named the
  first risk and nothing tested it. Rule: **before a design freezes on released checkpoints, read
  each arm's loss on held-out text and the timing of the event a window is placed against (not the
  scored statistic); a window derived by scaling from another model is checked against the arm**. Same unit, from `/challenge-pr` on #332:
  three checks in the write-up (the held-out table, TL equivalence, R3–R6 against their safetensors)
  were run in scratch with no producer or record; and a half-rise on a slow ramp (Hapax's mean) was
  reported as a formation date. Rules: **a number in a write-up has a committed producer and a record
  before the PR**, and **a half-rise date is read only where the series has a transition; on a ramp
  the rule's crossing is set by the window**.
- 2026-11-09, S4 U2: Blocked 150 recommended more prompts because "the binding limit is the unit
  count". U1's record already showed plant B at 1 of 7 units at 6876, flat across doses, and split
  by transition it would have shown why: layer 0 is never turned at dose ≤ 1 (fresh inits
  included), and layer 1 is saturated at V's plateau. The 64-prompt check failed exactly that way
  (0.03), and the first write-up's cause ("the dose, not the structure", then a structural reason)
  contradicted itself until `/challenge-pr` on #334 split the record. Cost: one unit spent
  confirming what the record held. Rule: **when a positive control fails, split its share by unit
  kind (transition, layer, prompt) before proposing more units or doses; a pooled share can hide a
  kind that cannot be turned, and a kind that is already saturated**.
- 2026-11-09, C7 (i) U1: F's frozen label was a first-order split of Δ‖m‖², and G2 checked it
  only on a 1e-3 plant. On the real blocks 20–22, the remainder exceeds half of Δ on most
  block × prompt cases at steps 0–8 (the no-train control) and from 8000 on, and from 4000 on
  the first-order sign is opposite to the exact one on up to 13 of 21. So the frozen label is
  unreadable at 9 of 18 steps. Only the exact Shapley split, added beside at the freeze, can be
  read. The first write-up said "late only", and `/challenge-pr` on #342 recounted it. The gate's
  plant was far smaller than the real updates, so it could not have seen this. Rule: **a linearised statistic's gate plants at the real update's
  size (here ‖Δx‖/‖x‖ read from the stored states), and the exact form, where one exists, is the
  primary**.
- 2026-11-14, C4 (found at its close-out): the registered reading compared the two arms'
  half-rise dates, and its tests planted only series that rise once to a plateau. On the flat
  arm the centred count rose to 2.4× its plateau through a transient the harness arm does not
  have (the centred energy falling at nearly every transition past block 0), and settled on the
  plateau's two transitions only by 640. So "neither" is the rule's correct output, and the two
  dates are not of one event. The per-transition table that shows it was on disk at the reading
  and was first drawn at the close-out. Cost: none in compute; the label's meaning, and a paper
  paragraph that has to say so. Rule: **a date compared across arms is planted with the shapes
  the intervention can produce (an overshoot, a second rise), and the reading carries a
  same-event check fixed beforehand (here the set of transitions at the date against the
  plateau's)**.
- **2026-11-16, training symmetry §10 (E0's backward pass): a gate whose control could not
  pass, and a budget rule fired on a bad timing.** (i) G2 required the one-batch gradient of two
  *visible* biases to agree in sign with their own motion over an interval (≥ 0.6) before "move"
  could count. The query bias sits at 0.47–0.64 at every cell (a visible bias with batch-to-batch
  noise far above its drift), so G2 failed everywhere and move, the statistic tying the
  gradient to what training did, became description. A smoke run on 16 rows would have shown it.
  (ii) The design dropped 410m to 256 rows "if the 410m arms would pass 1.5 h". The estimate
  (100 min) was extrapolated from 8-row passes whose wall time was mostly model loading. The
  whole batch took 45 min, and 1024 rows would have fit. Cost: 410m read on a quarter batch
  (§10.1 Parked 3, ~80 min to redo), and a label resting on two of its three statistics. Rule:
  **a gate's control is run on the smoke slice before freezing, and a budget rule's timing is
  taken on a slice large enough that loading is under a tenth of it**. (iii) The review-fix
  commit ran `./scripts/check.sh | tail -1 && git commit`: the pipe's status is `tail`'s, so a
  failing gate (a main-tree path default, `tests/test_no_hardcoded_repo.py`) was committed and
  pushed, then fixed in the next commit. Rule: **gate on the script's own exit status, never
  through a pipe**.
- **2026-11-17, training symmetry §11 (b_K zeroed): an answer rule with one reachable outcome,
  and an arm described from memory.** (i) The primary statistic was r = d / e_I: what zeroing
  the key bias does, over the arm's own rounding error. To second order r ≈ 1 + e_Z / e_I − ρ
  (ρ the two errors' correlation term; `/challenge-pr` on #357, finding 1). If b_K is the floor,
  r ≈ 1. If b_K plays no part, zeroing still re-rolls the rounding, so r ≈ 2. Both read
  "comparable", which the answer rule mapped to "matters". So the answer was fixed before the
  run, and it read "matters" at all six cells. The design had G0 (the zeroing is exact) but no
  planted null run through the *label rule*. Its thresholds were not placed. The reading came from
  the description line e_Z / e_I (0.004 on 410m's float32: b_K is 99.6 % of the error). Rule:
  **a label rule gets the calibration gate too: write each outcome's expected statistic under the
  null and under the effect, in closed form if no plant is cheap, and refuse to freeze if two
  outcomes land in one band. When the effect may itself be the floor a statistic divides by, the
  primary statistic is the counterfactual floor (the edited arm against the reference)**. (ii)
  The design said H16 had "fp16 scores and softmax". In transformers 4.44, RoPE's float32 cos / sin
  promote q and k to float32, so the scores are float32. One `_attn` spy on the loaded model showed
  it. Rule: **an arm's precision is checked on the loaded model before the design freezes, not
  taken from the library's reputation**.
- **2026-11-17, training symmetry §12 (b_K against A5's V): a planted effect whose top dose was
  not placed.** G1 scaled KBn up to × 1024 and asked whether the count moved. It never did, so the
  gate failed and "holds" lost its intended unit (headroom in multiples of b_K). The count's
  deciding entries sat in early layers, which b_K's rounding does not reach (`MATH_TRAINING_SYMMETRY.md`
  §12.1). The design chose not to read the record's margins before freezing, to keep the choice
  of reading blind, and so had nothing to place the top dose against. A first draft of this
  rule placed it from the largest error against the nearest margin (480×). That rule would
  have passed × 1024 and failed the same way (`/challenge-pr` on #358, finding 2). Rule: **a
  dose ladder's reach is placed before it freezes, per entry: each margin against the error at
  that same entry, from the intact arm only (it does not reveal the edited arm's outcome). Pick
  the reading by where its deciding entries sit relative to the effect's known locus, or the
  test has no power whatever the ladder**.
- **2026-11-26, C9 U3: a planted move that also moved the statistic's own reference.** The gate
  shifted each centred series one grid step later and asked for 2000. The half-rise is read
  against the median of steps 1000–4000, so shifting the series moves the plateau too, and three
  arms still read 1000. A dry run on seed 0's published series (the development set, before
  any seed 1–9 record) caught it before the push. The half was dropped and the design says
  why. Rule: **a shift plant is checked against what the reader normalises by; if the plant
  moves that reference, it tests the reference, not the reader. Dry-run every gate check on the
  development set before the code is pushed.**
- **2026-11-30, C8′ (h) and (j): a presence rule with a cliff used to compare arms that sit at the
  cliff.** Rule T reads "transient" when a majority run spans ≥ 16 updates. It was built to date
  transients far from that edge (C4, C8), then reused in (a), (h) and (j) to compare overshoots of
  nearly equal size. (h)'s "timing" held by one prompt at 304; (j)'s BKX, 1.8 % smaller in step
  than (h)'s arm, read "none" by one prompt at the same state, and §3.92's headline was weakened
  the same day. The per-state counts that differ between the arms (BKX a majority at 4 of the
  matched grid's 6 states from 280, BKL never more than 3 of 7) were in the records all along, and
  no rule read them; read now, they are post hoc. Rule: **before a
  thresholded rule compares arms, check on the records already in hand how far the arms sit from
  its threshold; if a one-vote change flips a label, the comparison needs a graded statistic, not
  more arms at the same cliff**.
- 2026-12-01, C8′ (m), P-SCH12 (`/challenge-pr` on #410, finding 1). The drafted falsifier scored
  R_m's "late above early" and "alike, within" rows. At n = 256 the sign-flip separates any two runs
  (U1's same-recipe pairs: p ≈ 5e-5, "above, within"), so under no effect the first fired only
  when the noise pointed late and the second never fired: a null effect was scored by the noise's
  sign. Two reviews and the user's "as drafted" passed it; the third review ran the rule's own
  test on the calibration's replicate pairs. Replaced before the merge by a bound against R (a
  second review corrected this entry's first wording of the rule, which had it backwards; checking
  that review's own "fires on every pair" on the record found the pair that sets R sits on the
  bar). Rule: **before a falsifier is signed, score it on the calibration's replicate pairs, in
  both signs: it must fire on each no-effect pair whichever way its noise points, and never on the
  positive control; and say what it means in units of the control**.
- 2026-12-02, C8′ (n1) U1 (`status-C.md` "C8′ (n1) unit 1"; `/challenge-pr` on #426, finding 2):
  the read re-ran (m)'s three checks and the write-up said "checks pass". The checks read only
  B_K↑, BKR, BKD and BKL, and all four were reused from U1c, so they re-stated U1c's numbers digit
  for digit. None of the five new record sets entered a check, so they could not have failed. D1
  (reuse U1c's S) was the cause; the design never asked which arms the gate touches after
  reuse. The positive control on the new order (BKR − BKL_R, 5.6 per item) was free and was
  described only after the review. Rule: **when a design reuses records, list the arms each check
  reads; a check touching none of the new records is a re-statement, worded as one, and the new
  records get a control of their own**. The same review found the "the order's shift" bar (R) was
  set by the high-count recipe, not the read arms' (finding 1).

- 2026-12-05, B7′ (c′) unit 0 (`design-B7pcp.md`, `/challenge-pr` on #461, findings 1–2): the
  design estimated each pair's positional chance within (cell, head, prompt, 32-position bin),
  copying B7's N0 bin. Label-free counts taken only after the review showed a median of 2 rows a
  bin. That left E undefined or 0 by construction for about half of the late self and prev
  rows. The null arm also permuted without the validity limit E used, so E was biased under it.
  Rule: **before a per-stratum estimator freezes, count the strata it will run on (rows per
  stratum, single-valued strata) with the labels dropped, and make the null plant draw from
  exactly the set the estimator conditions on**.
- 2026-12-05, again, the same day, B7′ (d) unit 0 (`design-B7pd.md`, `/challenge-pr` on #464): the
  design's family (do the newline-dropped fits bring the code/LaTeX prompts' negative-head count to
  the prose range?) was decided by A2's stored β before any fit. Heads that barely attend the sink
  were already negative, so the unit closed at unit 0. Rule, extending the one above: **before a
  design freezes, tabulate the already-stored records its family reads (here the per-head β split
  by sink mass), and ask whether the readings are already fixed by them**.
- 2026-12-05, S4′ U0 (`design-S4p.md`, caught before commit): the first draft named heads'
  roles at an absolute score of 0.5 (previous-token, induction, self). The stored probe on R2
  reads 0.08 at its last step on random tokens, so the rule would have named no induction head on
  any toy. Roles are now relative: the top head per layer, above the fresh inits' largest. This is
  the rule above applied to a threshold: **before a threshold freezes, read its quantity's stored
  range on the nearest model already measured**.
- 2026-12-06, S4′ U1 (`design-S4p.md` "Before the freeze", caught before any training): known
  answer (i) said a fresh init's loss is within 2 % of ln 5000 = 8.52, the uniform-logit value.
  `s4.toy_init` reads 8.82–8.83, and R2's own step-1 checkpoint reads 8.833: the logits have
  std 0.8 at init, so the expectation is ln V + σ²/2 = 8.84 (`tools/math_checks/s4p_init_loss.py`).
  The check would have stopped the harness for a reason that is not a harness fault. Same rule,
  applied to a known answer: **a known answer's value is measured on the reference (here R2's
  earliest checkpoint and the init function) before it is written as a bar**.
- 2026-12-06, C8′ (n2)'s close-out (`/challenge-pr` on #468 at `b5b1eaa`, findings 1–2): the close
  carried (n3) as "two more orders give 5 of 5, a sign test p 0.031 across runs", counting B_K↑'s
  order (where the hypothesis came from) and BKR's (its sign fixed by a raw contrast already read).
  Only orders trained after the rule are draws from the null, so (n3) as costed could reach 0.125,
  and the honest cost is ≈ 10.8 GPU-h, not 5.4. The same close called the size's spread across
  orders "beyond item noise" with per-item CIs, on a harness known not to be deterministic, and
  compared a mean |difference| with a mean. Rules: **a cross-run test counts only runs made after
  the rule; a run that produced or nearly fixed the hypothesis is not a draw**, and **a spread
  across runs is attributed to the varied factor only against a re-run that holds it fixed**.
- 2026-12-07, C8′ (p″) (`/challenge-pr` on #470, findings 1–2): the design asked whether late
  stays flat at larger factors, so that "flat" would support "timing". Its own "Seen before"
  section held BKL_3's loss bump (0.10), and (n2)'s logged losses held BKup_3's at the same factor
  (0.74): a 7× gap in the step's effect on the loss was known before any arm trained, so "flat"
  could not separate timing from that gap, and only "present" could have said something new. The
  close-out then called the gap a confound, though the step-matched pair (BKM_3 0.60, BKL_3 0.10)
  already shows it downstream of timing (a mediator, not a confound). Rule: **before a design
  freezes, write what each outcome would mean against every quantity already read on the same
  arms; an outcome that the seen numbers already explain is not a test**.
- 2026-12-07 (C8′ (p‴), `/challenge-pr` on #471, finding 1): the null re-ran the **twin** (an
  unperturbed run) to set a bar for **arms** that went through an overshoot, and D2 rejected an arm
  re-run because "every late S subtracts the twin". But S = arm − twin carries both runs' noise, and
  the arm's is likely the larger part (the one overshoot pair measured parts by 0.13, the twin pair
  by 0.016). The close-out then wrote "(p″)'s flat was the bar's" on that bar. Rule: **a null for a
  difference re-runs the noisier side of it, or both; name which side's spread the bar holds**.
- 2026-12-07 (C8′ (s2″), `/challenge-pr` on #472 round 2, finding 1): R_saddle compared a one-probe
  SLQ share ν₋ beyond a placed cutoff δ = 1 % of λ_top; 68–92 % of each negative mass sat on the one
  Ritz value nearest −δ, so ν₋ flipped the 272 comparison at δ = 0.5 % and read "less" at 5 %. The
  close-out still cited it as "if anything, less". Rule: **a placed cutoff on a statistic with one
  draw gets its sensitivity (two other cutoffs) computed before the reading is worded**. The same
  three designs cited no `tools.design_preflight` report, the second time after #470 (CodeRabbit).

- 2026-12-07, C8′ (s2⁶) (`c8ps2s.py`): a check that the new Lanczos code's first 10 coefficients equal
  the stored run's to 1e-3 was placed without running it; the batch (35 GPU-min) then failed it at
  every state (0.5–0.8 %), making the read descriptive. A 2-minute dry run of 10 steps on one state
  before launching would have measured the agreement first. Rule: **a check that compares new code
  with a stored run is dry-run on one item before the batch, and its tolerance is set from that.**
- 2026-12-08, C8′ (s1′c) and (s1′d): both designs used a same-recipe re-run as "another arm at the same
  dose", with leans of 20 % and 15 % on "the arm's". After the read, a CPU minute showed the re-runs
  are 0.25–0.4 % of the arm's step from the originals at 288 (they share 256 and differ only by GPU
  nondeterminism), 15–29 % at 352: replication at 288–320 was close to forced. (s1′d)'s re-run was
  trained before the check, and (s1′c)'s own design already said "the same code, seed and order"
  without drawing the consequence (`/challenge-pr` on #474, finding 3). Rule: **a re-run used as a noise control has its distance from the original,
  at the read states and against the effect's distance, measured before its design's lean is written**;
  "the arm" it can rule out is named (nondeterminism, seed, order).
- 2026-12-09, C8′ (s1′f): the design's fallback (one second arm, its span from ln S linear in span
  through (8, S_X) and (16, 5.61), aimed at 1.06) could not aim at 1 update or more once S_X ≳ 2.38 (CodeRabbit on #476: at 2.2 it aims at 1.77, so 2), and ln S
  linear in span cannot pass through S(0) = 0. S_X came out 2.41, so the unit closed "not size-matched"
  with its fallback unusable; (s1′g) then re-asked the question with a span chosen after seeing S.
  Two lines of arithmetic over plausible S_X before the freeze would have shown the dead region.
  Rule: **a design's fallback rule has the range of first outcomes it can serve computed before the
  freeze, and its model of the knob is checked against the knob's known end points (here S(0) = 0)**.
- 2026-12-09, C8′ (s2⁸) (`/challenge-pr` on #476 round 2, finding 1): R_skip split two hypotheses at the
  arithmetic midpoint of two S values and had no "between" cell; its boundary test let a half-and-half mix
  take any label. The arm landed between (paired CIs excluded both pure readings) and the rule printed "the
  count", which the close-out first reported as the finding; on ln S (the scale the unit's other rules
  used) the same rule prints "update 262". The design's own Worth challenging 2 had named the midpoint as a
  convention. Rule: **a rule choosing between two point hypotheses has a "between" outcome when the CI
  excludes both, and its midpoint's scale is the one the rest of the design uses**.
- 2026-12-09, C8′ (s2⁹) (`/challenge-pr` on #477 round 2, finding 3): R_cs ranked κ against S over ten
  arms that differ mostly in window length, so it could not tell "the calm goes with the excess" from
  "the calm goes with the count" (κ ranks with the count at −0.788, with S at −0.790); the reading
  that mattered, the count-matched sk/w5 contrast, was a beside. The third frozen label in a row
  ((s2⁸), (s1′i), (s2⁹)) decided by a reading added after it. Rule: **before freezing a label on a
  correlation across arms, compute the same rank statistic against each confound the arms share
  (here the count of high-rate updates); if they coincide, the frozen statistic is the contrast that
  holds the confound fixed.**
- 2026-12-11, S4′ U2 (`trackS_subspace/status-S.md` "Confound (review of `q2`"): Q2′ needs all 9
  rises read on stable runs, and the stability rule retrains an arm only when 2 of its 3 seeds are
  unstable. With exactly one unstable seed, the case between the two rules, Q2′ can read at best "not
  asked" (≤ 8 of 9) on every transition, if its Hapax precondition holds. Hapax s0 landed there on the first day. The freeze, two
  `/challenge-pr` rounds and CodeRabbit read each rule alone; the gap showed only when the aggregate
  was traced end to end against the readings on record (Blocked 236). In the event it did not decide
  Q2′: by 07:55 every transition also lacked a read rise on some stable run, so (under the
  precondition) Q2′ was "not asked" on two counts. The 9-of-9 requirement on a rise that can be refused or absent per run was the
  larger exposure, and it too was not costed at the freeze. Rule: **when one frozen rule
  removes runs and another sets how many runs a reading needs, list the removal counts (0, 1, 2, …
  per arm) and write down what the reading does at each, before the freeze**.

- 2026-12-13, C5 M1n: the first version of the Gaussian-matched null read D = 0.17 and ρ = 0.58 on a planted series that *was*
  Gaussian (a fresh Z per state; one resample of a sample covariance at n / d = 3): the planted-null check, run on synthetic clouds
  before any model, was what found it, and the design was revised before a real output existed. Then a ratio gate (relative
  error of the null's m₁) refused on the centred cloud, whose m₁ is ≈ 1e-5 by construction, and was amended after being read. Rules:
  **run the planted null through the whole readout before the thresholds are placed (not only the effect); a gate on a quantity
  the frame zeroes is absolute, not relative, and says so before the run.**
- 2026-12-16, X19f: the rule "below (above) all 20 random draws' medians" has a 1/21 false-positive rate per side only
  *unconditionally*; X19f fixed its 20 reference draws once (seeded) and the gate's null asked 10 more draws to land inside them in
  ≥ 8. They landed inside in 7 (a ≈ 6 % event even when exchangeable), and 200 further null draws showed why: against these 20
  references "away" fires 18.5 %, "toward" 3.5 %. The gate did its job (no state's direction was read, Blocked 240), but the
  design should have measured the fixed reference set's conditional rates before freezing, and a 10-draw check at ≥ 8 had a
  ≈ 6 % failure rate by construction. Rule: **a rank rule against a fixed reference set is calibrated against that set (many null
  draws, each side's rate), not by the unconditional 1/(N+1); and a gate's own failure rate under a true null is written down
  beside its bar.**
- 2026-12-16, C8′ (s3r): the design fixed an out-of-sample "spike check", but (1) one of its two arms, the flipped swap, was
  nearly a mirror of an arm already in the table, so it could fail only through a strong nonlinearity (a linear response
  predicted 1.973, and it read 1.981); and (2) it never said whether the check is scored at the point or at every CI corner,
  as the wordings are. The other arm passed at the point and failed at the upper corner (Blocked 241). The cut-offs were the
  post hoc table's own extremes. `/challenge-pr` on #485 round 4 found all three. Rules: **before freezing a check, write what
  the simplest model already in hand predicts for each arm; an arm that model predicts is not evidence for the check. Every
  rule says at which estimate it is scored.**
- 2026-12-17 (CodeRabbit on #486): **seven designs in a row froze without a `tools.design_preflight` report or an
  argued omission**: C8′ (s3m), (s3p), (s3q), (s3r), C10's U3/U4, X19, X19′ (12-14 to 12-17). Before that the
  omission was argued each time ((s3v), (s3f), C5 M1ae). Nothing checks for it; each design copied its predecessor's
  sections, and the predecessor had dropped it. Dated notes were added to all seven, after output and marked as such.
  Rule: **the design template's last section is "Preflight", filled or argued; a design without one is not frozen.**
  Built the same day: `tools/lint_repo.py` rule 13 (`design-preflight`), with the 39 older designs grandfathered.
- 2026-12-17 (#486 review 3, Blocked 242): **X19 closed at its 5-unit budget, and the next "continue" opened its Parked
  rows as a new thread, X19′, with its own budget.** The budget rule said when a thread closes. It said nothing about
  whether "continue" could open its Parked rows straight away. So a budget could be renewed without the user saying so,
  and it had no force as a stopping rule. The user chose 242 (b). Rule (`CLAUDE.md`, the phases section): **a
  budget-closed thread's Parked rows wait for the user, even on "continue"; only an extension on the record reopens it.**
  `/challenge-pr` on #487 found the first wording attached "then" to the extension; reworded the same day.
- 2026-12-18 (S4′ U3, X21): **three rules that could not do their job, found only on output.** (1) Qc′'s gate plant
  (i) scores a head by its positional part alone and needs its kept pairs typed; but a B7 partner needs a row above 0.5,
  and the positional rows top out at 0.13–0.25 on every seed and step, so the plant had no pairs and could never pass
  (`status-S.md` "S4′ unit 3"). One read of P's row maxima before the freeze shows it: "a largest plant the design cannot
  see". (2) X20f's rule picked the class with the largest summed excess, comparing shares with gains over unequal reader
  counts; the winner moves with the normalisation (`status-C.md` "X21 X20f"). A plant per class would have shown it.
  (3) `design-X21.md` froze X20f and X20e with no preflight section, a day after rule 13 was built: the lint runs at
  check.sh, after the freeze's commit. Rules: **run `python tools/lint_repo.py` before committing a freeze; a gate's
  plant is run once at one step before the freeze to see that it makes the objects the gate types; a rule that ranks
  classes puts them in one unit and is shown to name each class's plant.**

- 2026-12-18 (`/challenge-pr` round 2 on #488): **two gates that could not do their job, again.** (1) S4′ Qc′'s plant
  gate cannot fail once a plant has pairs: the plant's partner is its own argmax by construction, so its bars are
  1.0 / 1.0 always (35 of 35); it was frozen 12-10, passed U3b's sharpened plant, and was quoted as making "content" a
  reading. (2) X20g's gate checked the null sides of G and P but not of V, the counted statistic, whose null draws sat
  in the same record and fail (3 of 5 "lower"). Rules: **a gate's plant must be able to fail: write the plant's
  expected table and ask what would make it fail; a gate checks the null side of the statistic that is counted, by
  name.** The same day U3c's proposal (249) repeated (1) for a C_emb plant; caught at the freeze, before output, by
  asking "what would make it fail".

- 2026-12-19 (X19g″, `design-X19g2.md`): **a bar placed against all-or-nothing plants, with a positive control on
  hand and unread.** The suppression bar S− ≥ 0.25 was checked only against plants at S− = 1 and 0; the design named an
  external positive control (`L12H12`, arXiv 2610.04119) and quoted it "beside". On output the control sits at
  S− 0.056–0.092 from 8000 on (400× chance, the most suppressive of 20 heads) and reads "neither" at every step, so
  the rule cannot call the one known suppressor in the model; nor the in-design induction heads (`L8H6`, `L7H1`:
  S+ 0.07–0.20, median own-id rank 48–49 k of 50 k), so all 140 head-steps read "neither" (`/challenge-pr` on #489
  finding 1, which the first version of this entry missed). The same review found the probe could not tell a
  duplicate-token head from a prefix-matcher (a verbatim repeat matches both); a shuffled probe showed the latter. The target's own numbers (S− ≤ 0.0007) carry the
  reading, not the bar. The attention plants (all mass on one class) also pass by construction, the 12-18 pattern.
  Rule: **when a positive control exists, read it once before the freeze, on the real inputs, and place the bar
  against it**; reading a control is not reading the target. A bar that the control misses is a refusal shape, not
  a placement.
- 2026-12-19 (X19h, `/challenge-pr` round 2 on #489): **a date rule whose one side was on record, and a tie on a
  plateau.** The OV turn's floor was already dated by C10 U1's records (median E2 0 from 1000), so the frozen rule
  could read "apart" only if IOI's floor fell elsewhere; and the floor is a plateau (exactly 0.0 at 1000–3000), so the
  frozen "earliest tie" chose the label (the latest tie reads "apart"). The PR then called the label "robust to the
  tie-break", which it is not. Rules: **a statistic already fixed by records on disk is named as such in the design
  (the test is then of the other side only); a rule that takes an argmin states what it does on a plateau and is
  tested on that shape before the freeze.**
- 2026-12-19 (X19h′, `design-X19hp.md`): **a selected head set whose selection strength was never looked at.** The
  floor set was the 17 heads whose direct S − IO write was largest at 2000; those writes turned out to be 0.007–0.068
  logits (the top one a paper head), against mean ld 0.77–2.18 at the read steps, so "floor-selected" barely selects.
  The selection runs before any scored output, so its scores could have been read and a strength floor placed
  before the freeze. Rule: **a design that selects a set by a score states a minimum for the score (or a rank
  test of the selection against random sets) and the selection pass is read before the freeze.**
  **Again the same afternoon (C8′ (c), #489 round 5):** the near-zero-v floor (1/100 of the median √v̂) was placed
  without looking at √v̂'s distribution, though √v̂ is an input, not the outcome. The rows that mattered sat at
  0.04–0.08×, between the floor and 1×, so the frozen Q1 read "curvature" while the beside found the effect. Rule, as
  above: **an input's distribution is read before a threshold on it freezes.** The same design's second null (the flip on other heads) was not
  size-matched: random heads are more repulsive than the copying set from 3000 (X19h's own result), so their flip
  edits 1.4–2× more, and the write-up read "N2 lowers it as much" as "the layers', not the set's" (#489 round 3).
  Rule: **a null that changes which heads are edited matches the edit's size, or the design says why it cannot.**
- 2026-12-19 (X19h's order beside, #489 round 4): **a split read as "one side's" when the average is the quantity.**
  "The 2000 floor is BABA's" read accuracy per order; overall accuracy is their mean, and the shared part of the
  logit difference was as low at 2000 as at 1000, so both orders shared the floor and an order preference rode on it.
  The addendum also called itself fixed "before its output", though the 2000 split was already on record. Rule:
  **a by-group split reports the shared part (the mean) and the group part (half the difference) before naming a
  group; "fixed before output" names what was already on record.**
- 2026-12-19 (X19a⁗, #489 round 4): **a gate whose plants live in the measurement's own basis.** The planted spans
  were built from the same per-prompt PCs the measure reads, so a planted edge always read sharp, and a smooth real fade
  was written up as "no edge". Planted in a basis shared across prompts and read on the left-out prompt, a sharp edge
  fades the same way. A second slip: the advice to X19c ("not a small k") rested on counting PCs equally, a
  weighting the design never fixed (variance-weighted, PCs 1–50 carry 88 %). Rules: **a claim about a profile's shape
  is gated by plants built outside the basis it is read in; advice to a downstream design names the weighting it
  assumes.**
- 2026-12-27 (`/challenge-pr` on #495): X19d's substitute rule had two words for a q the edit alone moves, "kept"
  (near the edit's effect) and "restored" (near the control). The windows overlap when the effect is under twice the
  bar, the gate's own numbers were in that range, and the first branch won silently. Found before any arm was read
  (amendment 3). Rule: **a rule with several words is tested on a point inside every pair of its windows.**
- 2026-12-28 (X22 X4, `design-X22b.md`): **a control whose size was matched to an edit that was not the same kind.**
  X4 removes each token's component along one shared vector; its control *added* a random vector of that length. The
  component's share of the state grows with depth (0.02 → 0.45), so the control shook deep layers more than shallow
  ones and manufactured falls (seed 8: 5 against 2), which the rule then read as "no reading". Rule: **a removal's
  control removes (project out a random direction of the same states), or its effect on the counted statistic is
  shown at a state with a known answer before the freeze.**


## 7. Literature found after the construction was built

**Instances.** §3.22's self-repair framing turned out to be CoAx (published
2 months earlier), corrected same day by §3.28. Phase 1's framing ignored a
causal-mask theory that existed since Nov 2024 (`2411.04990`), which Pythia
should have been compared against all along. §3.52: reading that paper changed
three constructions, and F0 had measured a proxy.
2026-10-15: `design-A.md` froze B2a's question on "2604.01978 §General value maps and effective
low-dimensional dynamics"; no such section exists there. It is 2609.28448 §6.1, whose LaTeX was
already in `docs/readings/`, and it puts the reduction on V's invariant subspaces with Q = K = I,
which changed B2a's primary object. Found at B2a's scan by fetching the cited paper before
designing on it. Rule: a design that quotes a section by title names the file it was read from;
a `grep` of `docs/readings/` for the title is the first step of the scan.
2026-10-24 (#270): the correction above, and B2a, B3, ROADMAP and C2's new citation after it,
numbered 2609.28448's sections wrongly (§6.1 for Sec. V A, §6.2 and §7 for V B, and four more);
the paper is REVTeX and numbers them in roman, and the repo's numbers match no rendering found.
A referee checking `paper/`'s `\citep[\S{}6.2]` would have found no such section. Found by
`/challenge-pr` reading the source's `\section` order. Rule: a section number is copied from the
PDF as printed, never derived; a reading note (`docs/readings/<id>.md`) holds the paper's section
map once, and citations point to it.
2026-10-22 (C2 unit 1): two rows written from summaries were wrong on the point a design leaned
on. `lit-S2.md` said the gradient-flow energy "decreases" (the texts: non-decreasing; no S2 rule
moved, since S2 counted drops as violations); `lit-C2.md` gave Bernas et al. as "anisotropy of
embeddings along Pythia ... checkpoints" from the abstract, and C2's F9 leaned on it, but the
paper's Pythia activations start at step 10 000, past the break's window. Found by reading the
texts before the draft cites them. The same unit then repeated the pattern one level up:
`/challenge-pr` on #253 found that the fetch summary of 2312.10794 §3.4.1 had dropped that the
monotone energy there is V-weighted, not E_β (the LaTeX was in `docs/readings/` all along), and
that "no suite" came from listing Hub branches when the checkpoints were tags. Rule: a fence or a
design line that leans on a cited claim names the claim's mark; a draft states an [A] row only
for what its abstract says and an [S] row never; a paper whose source is in `docs/readings/` is
read there, not through a fetch; "not available" is checked against every way a host stores it.
2026-10-23 (C5 unit 0): C5's scan, the first to search "massive activations" × "Pythia checkpoints",
found 2510.06477 (Oct 2025): σ₁²/‖X‖²_F, the BOS norm and the sink read on Pythia-410m's training
checkpoints, "emerge together around step 1k". C2's scans (2026-10-18, and unit 1's delta) searched
for anisotropy and the energy along training, not for massive activations or sinks, so C2's draft
closed with F9 saying published anisotropy along Pythia starts at step 10 000 and a §8 that does
not cite it. Found before anything was posted; carried to C2p. Rule: a scan for a statistic also
searches the named mechanisms a referee or fence offers for it (here §8's own "massive
activations and attention sinks"), each × the model family × "training checkpoints".
2026-10-24 (C2p unit 2): the same paper, one level down. `lit-C5.md` took its "around step 1k" as a
date and C5 stated a lean from it ("about 1000, not 512") and then reported the lean wrong. Its
appendix B.1 reads Pythia at steps 1, 1k, 2k, 4k, … on one GSM8K prompt, so "around 1k" is the
first checkpoint after step 1: a bound, (1, 1000], that contains both of C2's dates. Its training
figure reads entropy, sink rate and the BOS norm; σ₁²/‖X‖²_F is read in depth only. Found by
reading the paper's own checkpoint list before §8 cited it. In the same read a fetch summary said
the row's quote "in more than one stage" was not in the paper; the raw HTML had it (it is about
depth). Rule: a date taken from a paper names the paper's grid beside it; a fetch summary's
"not found" is checked against the raw text before it is acted on.
2026-10-30 (C2p readings audit, `trackC_writeup/lit-C2p-fulltext.md`): with every cited source's
LaTeX in `docs/readings/`, six of the draft's citations needed fixing, and the run C2 unit 1 had
searched suites for, a Pythia model with a different warmup and checkpoints inside it, was in a
paper the draft already cited for something else: Belrose et al. trained `pythia-70m-warmup01` (a
14 300-step warmup, released on Pythia's grid) "to isolate the effect of LR warmup", and their
figure shows the n-gram minima moving with it. C2 had read that paper for its trough only. The
§10 misattribution (Pendharkar) came from a fetch that read 100 000 of 119 909 characters. Rule:
when a scan asks "does a run or result X exist", it greps the full texts of the papers already
cited for X's terms (here `warmup`) before searching outside; a claim from a part of a paper the
fetch did not reach is not stated.
2026-11-02 (#304, ROADMAP §7c): the row, the status page and the chat answer quoted Cammarata's
"We haven't looked over training" as said of language models, from a fetch summary. In the essay
(line 390 of the local copy) it is said of MoE experts, and the essay had watched neurons form
over training in a retrained InceptionV1 (line 690, "the movement is local"). The full text was
saved locally in the same session and not grepped before the quote was written. Found by
`/challenge-pr` on #304, finding 1. Rule: a quote taken from a fetch summary is grepped in the
raw text, with its context, before it is written down.
2026-11-07 (T5's close-out): U4's bar floor (0.2, Blocked 133) was placed on `pythia-410m`'s
largest seed pair at 143000, seed 5 against seed 4. Blocked 133's options showed the split (seeds
3 and 4 at 0.23, the eight at 0.39–0.43) but not why: the PolyPythias paper names those two as its
only outlier runs, with loss spikes, the repo had said so since 2026-10-02
(`p1d_cluster_ensemble/lit-1d.md` §10 row 1), and A5 had already decided the same question (its
D7 (a): "outlier runs are the recipe too"). Neither was cited when 133 was put to the user; U5
found the seeds again by their loss, and the close-out read the paper. The close-out's first draft
then said the floor was placed "as if the seeds were exchangeable", which 133's own text
contradicts (`/challenge-pr` on #315, finding 1). No label moved; Blocked 136. Rule: a decision
about released seeds cites the release's account of them and the project's earlier decision on
the same seeds before it is put to the user.
2026-11-08 (S4's scan): Blocked 147 put S4 ("train a toy") against C4 ("train 70m", about 2
GPU-days an arm) on training cost. Neither side's option said that the toy's untied arm was
already released. T1 had found the `timaeus/L2`–`L6` attention-only series (constant LR, no
warmup, 451 checkpoints) on 2026-10-29 and Parked it to ROADMAP §7b, a row S4's text never
pointed at. Nor did either option mention a released Pythia-shaped pair trained with and without
the loss on induction-predictable tokens (HAPAX, 2511.05743, `vanilla_1b` / `hapax_1b`). That
pair is closer to "does the break move when induction cannot form?" than either option. S4's
scan found both. No decision moved: the user chose S4, which now starts from them. Rule: a
proposed row's cost and inputs are checked against the other tracks' inventories and Parked
items (`grep` the row's model kind across `docs/lit-*.md` and the status files) and a
release search, before the option is put to the user.
2026-11-23 (C4′ (d)+(f) U2a, #373): the design says `lit-C4pdf.md` Parked 1 (Gupta et al.) is
read "before U2's records are read". It can change f's wording and whether D2 (b)'s kept-moment
branch is worth its hours. Nothing stopped the training logs: the runner's report quoted both
branches' loss peaks, the session relayed them to the user, and the first commit wrote them into
`status-C.md`. Gupta's subject is exactly that spike. The frozen rule was not exposed, but the
D2 (b) choice now is (`/challenge-pr` on #373, finding 1). Rule: when a reading is ordered
before a unit's outputs, the runner's brief says which logged numbers to leave out of its report
(here: losses past the first step), and the status file records only run health.
- 2026-12-07 (#471's session, answering the user's "have we considered the optimizer?"): Claude
  told the user the literature ledger had none of the warmup/Adam papers, from a grep of
  `docs/lit_ledger.md` for author names; the ledger keys on arXiv ids, and 2406.09405, 2207.14484,
  2410.23922, 2606.22389 were in four earlier scans (`check.sh`'s ledger check showed it). Corrected
  to the user the same hour. Rule: **"we have not read X" is checked by its arXiv id in
  `docs/lit_ledger.md`, never by a name**.

**The rule now.** Scan when a phase opens (before `design-N.md` freezes) and
before registering. Status: 📋 `CLAUDE.md` (already there; the misses predate it).

## 8. Git and PR mechanics

**Instances.**
- 2026-12-20 (found by the user): three folders (`Mets` on 2026-11-07's `main`, `Mets-work` on
  #491, `Mets-docs` on #492) and no merge since 12-13 left the current `STATE.md` in one worktree
  only; the hook printed `main`'s, a week old, and the user had to ask where the newest one was.
  Worktrees had already cost: imports from the main tree (09-24), an empty `data/` (LESSONS 1),
  an uncommitted STATE stranded in one, a whitelisted file whose only copy was in another.
  Rule (the user's): **one folder, branches instead of worktrees; a second folder only on the
  user's word, for one experiment, removed when it ends.** Both worktrees removed (their
  branches pushed and clean; `Mets-work/mutants/` moved into `Mets`). Status: 📋 `CLAUDE.md` Start 4.
- 2026-11-22 (C4′ (c) U3): two guards that "count only when tracked and committed" were both
  ignored by `.gitignore`'s deny-by-default allowlist: U3's pin `c4pc_gate3500.json`, and U1's
  `c4pc_declined.json` (#362). So a decline could never have been committed without `-f`. U1's
  test checked only an untracked stray, never that the real path could be tracked. The pin's
  first `git add` was refused, and `require_pin` refused too, so nothing was read on an
  unpinned gate. Both are now allowlisted. Rule: **a guard that depends on a file being
  committed gets `git check-ignore -v <path>` run on its real path when the guard is built.**
- 2026-11-09 (found by the user): `9388a24`, "Merge branch 'main' into claude/claim-c-close"
  (#296), settled `docs/ROADMAP.md`, `LESSONS.md` and `docs/cost_log.md` on main's side and
  dropped what the branch had added: ROADMAP row C7 (from `9e80f74`), a lesson-6 instance
  and #296's two cost rows. The PR merged with all three gone, and C7 was missing for 8 days
  while the outreach plan still pointed to "ROADMAP C7 (i)". Restored byte for byte from
  `9e80f74` / `61ca1c2`. Rule: **after merging main into a branch, list the lines the
  branch added that the merge no longer has** (`python scripts/merge_drops.py`, on HEAD after
  the merge) and read the list before pushing. Not a `grep -vxFf` chain: this box's `grep` is
  ugrep, which handles blank pattern lines differently, so the chain is never empty here
  (`/challenge-pr` on #338, finding 2). Not a `check.sh` gate: intended overwrites (STATE)
  are listed too.
- 2026-11-09, the same day, on #338 itself: #337 merged first, so #338 conflicted; the
  conflict was resolved in GitHub's web editor (`3432f2c`, committer GitHub) by taking
  main's side of `STATE.md` line 3, `docs/ROADMAP.md` §10 item 16 and `docs/cost_log.md`.
  #338's §10 note on C7, its cost rows and its line 3 were dropped; `merge_drops.py
  3432f2c` lists all of them. The note and the re-taken row were restored byte for byte from
  `8652245` (#339). #338's first row was left out because #338 should have replaced it, not
  appended a second row (`/challenge-pr` on #339, finding 1). Both drops (`9388a24`, `3432f2c`) were
  web-editor resolutions, which the rule above never reaches, and every PR edits line 3 and
  the cost log's tail, so any two open PRs conflict. Rule, **Claude's side**: when a merge
  leaves another open PR conflicting, Claude merges main into that branch locally, keeps both
  sides, runs `merge_drops.py`, reads it and pushes before the user merges (finding 2). Not
  done, the user's: a CI check that fails only when a merge drops `docs/cost_log.md` rows
  (finding 3; it would have caught both, without tripping on STATE's intended rewrites).
- 2026-12-06, a third web-editor resolution (`5d1574f` on #468): the user merged #434 alone,
  #468 showed as conflicting, and "accept all incoming" took main's side in every conflict. That
  reverted 9 files (STATE, ROADMAP, the cost log, the state log, `mutation.yml`, `pyproject.toml`,
  `tools/mutation_accepted.json`, two tests) to pre-stack versions, so CI failed. #434 was already
  inside #468, and a local merge of #468's tip with main was clean, its tree identical to the tip's.
  Restored by `7e1272f`, a commit with that tree on top of the editor merge (no force-push). The
  rule above held only for PRs Claude was told about. What prevents it: **the newest PR is the
  single merge point, its title says so, and no other PR is merged before it.** Merging an older
  PR on its own makes GitHub report conflicts that are not real.
- 2026-11-02 (#305): `./scripts/check.sh | tail -2 && git commit … && git push` committed and
  pushed `aaac0f8` with 2 tests red, because the chain took `tail`'s exit status, not check's.
  Fixed in the next commit (`16e400e`). Rule: run check.sh on its own, or redirect it to a file,
  and test its exit status before any commit.
- 2026-12-06 (B7′ (c″), on #468's branch): the same pipe again, `check.sh | tail -1 && git commit`,
  pushed `bca6a3f` with STATE.md over its 8800-byte cap; fixed in `d65f9eb`. Third instance: the
  rule lives here and in STATE's Hazards, and was still not followed in a long session.
- 2026-12-07 (C8′ (p‴) U0): the fourth instance, early in a fresh session: `check.sh 2>&1 | tail -3
  && … git commit` pushed `2f11653` with a new test file lacking its tier marker; the tail showed
  only the count "1 error(s)", the diagnostic itself was cut off (CodeRabbit on #471); fixed in `17c5133`. A rule written in three places did not hold; a mechanical guard would (a
  `PreToolUse` hook refusing a Bash command that pipes `check.sh` and then commits). Proposed in STATE,
  the user's (it changes `.claude/settings.json`).
- 2026-12-07 (C8′ (s1) U0): the fifth, in a fresh session with this entry and STATE's Hazards both
  printed at its start: `check.sh 2>&1 | tail -2 && git add … && git commit … && git push` pushed
  `e2b3f2c` with a `json-writer` lint error (a multi-line `write_text` whose marker sat on its last
  line); fixed in `525ac84`; nothing ran on the red code (the `ka` was re-made after). Five instances
  under the written rule; the hook in STATE's Blocked list is still the user's.
- 2026-12-10: the user chose the hook. `scripts/hooks/guard_check_pipe.py` (PreToolUse, matcher
  Bash; tests `tests/test_guard_check_pipe.py`) refuses `check.sh` piped without `pipefail` and
  any `git commit|push` after `check.sh` unless `&&` follows `check.sh` directly (or `set -e` is on);
  its first version let `check.sh > log; tail log && git commit` through (/challenge-pr on #478,
  finding 2: a guard tested only on the shapes its author had in mind). It is live only in a tree whose `.claude/settings.json` has it: the
  main tree's, which sets `CLAUDE_PROJECT_DIR`, once it is pulled past this merge.
- 2026-12-31 (X22 stage C1): the same shape outside the guard's reach: `lint_repo.py … | tail -3 && scripts/launch.sh …`
  launched the run with two lint errors in the commit it ran from (a test file with two tier markers, a design
  without its planted-null sentence). The pre-push hook refused the push; the fixes touched only a test and a doc,
  so the running code was unchanged. The guard watches `check.sh`, not the lint or a launch. Not yet a third
  instance of this variant; if it recurs, extend `guard_check_pipe.py` to `lint_repo.py` and `launch.sh`.
- #59 targeted another PR's branch; after that base merged, #59 merged into a
  dead branch and its work never reached `main` (cost twice).
- PR sizes: #24 +618k lines, #17 +146k, 2026-09-12's merge 51 commits /
  ~9.5k lines — not reviewable.
- A merge mid-session captured the branch at that instant; later commits sat
  unmerged (#56 → #57).
- The repo's `github_key` is dead; `GIT_SSH_COMMAND` pointing at it fails.
- Two Claude sessions shared one working tree.
- A cleanup deleted branches it had been told to keep: lesson 12.
- 2026-09-24: an Edit deleting one card line returned a transient
  "no verdict" error; after the retry, two card lines were joined
  (`status-1c.md`; cause not established). The `phase-card` lint caught it.
  After an error on an edit, read the lines before retrying.
- 2026-09-26: Claude created `../Mets-work` per the Start protocol, then read
  and edited four files by their absolute `/Mets/...` path anyway — the
  worktree existed but every tool call still named the main tree. Caught only
  because an import check run from the worktree failed (the new module was
  not there); `git status` then showed the edits on the main tree. Bash cwd
  also resets between calls here, so a `cd` in one call does not carry to
  the next. Fixed by
  copying the changed/new files into the worktree and `git checkout --` on
  the main tree before continuing. Creating a worktree does not make it the
  default target of anything; every Read/Edit/Write/Bash path in the task
  must be re-anchored to it explicitly, and it is worth one `pwd`-equivalent
  check right after `git worktree add` to confirm before the first edit.
- 2026-09-27: the fleet-onboarding commit `cbff98f` ("Add infra/") contained
  only `infra/prompt.md`; the deny-by-default `.gitignore` dropped
  `infra/rvm.env` without a word, so a booted instance would have run on the
  fleet defaults (py3.12, `pip install -e '.[dev]'`, an extra that does not
  exist). After committing a new file type, `git show --stat HEAD` must list it.
- 2026-09-28 (#108): `./scripts/check.sh | tail -2 && git commit … && git
  push` committed and pushed `72ccbc0` over a red gate (3 phase-card errors):
  the pipeline's status is `tail`'s. Fixed in the next commit. Chain a commit
  on `check.sh`'s own exit code (redirect to a log, then grep it).
- 2026-10-24 (#266): the same chain again, a third time: `check.sh | tail -2 && … git commit
  && git push` pushed `08cc1fa` over one phase-card error (a bare `§4.1`, which the lint reads
  as `PROJECT.md`'s) and a stale doc index. Fixed in the next commit. The rule above was in this
  file, not in the habit: redirect to a log and test `$?` before any commit in the same call.
- 2026-09-29 (#115): `git log --diff-filter=A -1 -- <record>` in the cloud
  container named `2225beb` as the commit that added P-I5's real-run record,
  and the code comment cited it. The clone is shallow (`git rev-parse
  --is-shallow-repository` → true) and `2225beb` is its boundary: every file
  "is added" there. The record was added at `bff93d7`, before battery v2. The
  hash happened to match at both. Found by `/challenge-pr`. On a shallow
  clone, ask the API for history (`/commits?path=`), not `git log`.
- 2026-10-07 (#158): the PR was merged at its first commit while its `/challenge-pr`
  findings were being answered, so `main` carried a headline the review had overturned and
  the fixes went into a follow-up PR. Nothing on the PR said it was not ready. Rule: **open
  the PR as a draft; mark it ready only after every `/challenge-pr` finding is answered on
  it** (CLAUDE.md Stop steps 8–9).
- 2026-10-07 (#161): #59 again. The per-head arm was stacked on #160 on the user's direction
  (base `claude/p1e-u2-attn`). #160 merged at 22:01:29Z and #161 at 22:01:36Z, before GitHub
  retargeted it, so #161 merged into #160's dead branch (`2e11613`) and its work never reached
  `main`. `./scripts/status.sh` then said "open PRs: none" and `STATE.md` on the branch said
  "#160 open". Found the next session by `git log origin/main..origin/claude/p1e-u2-heads`;
  landed unchanged by #162. Rule: **a stacked PR stays a draft until its base has merged and
  its base reads `main`**; after any merge, run `git merge-base --is-ancestor <tip> origin/main`
  (already the rule; not run here).
- 2026-10-15 (A1b): an Edit to `status-A.md` and the `git commit` meant to carry it went out in
  one parallel batch; the Edit failed (file not yet read), the commit landed without the
  pre-output note. Caught from the commit's stat before push, amended, then pushed. Rule: **a
  commit is never in the same batch as the edits it records**; check `git show --stat` first.
- 2026-10-24 (C2p unit 2, #268): a new `trackC_writeup/paper_slots.json` that a new test reads was
  never committed. The whitelist `.gitignore` drops any `.json` not named, and `git add -A
  trackC_writeup/` said nothing; every local test passed on the untracked copy. `/challenge-pr`
  found it by unpacking the commit. Rule: **a PR that adds a file type or a new non-`.py`/`.md`
  file runs its new tests on `git archive HEAD | tar -x` before the PR opens**, and checks
  `git status --short --ignored` for the new paths.
- 2026-11-03 (T5 U4a, `/challenge-pr` on #309, finding 4): every output was produced by a new,
  uncommitted `t5h.py` (code `24f9a6c81ed3`), and four threshold labels added for the lint before
  the first commit moved the hash (`a4b905cc3ed7`), so no commit produced the records. Re-run at a
  committed hash (`b9e5724ac9d2`, `d8927fb`): all equal, the shard's sha256s too. Rule: **commit
  the producer before the outputs it names, and run the lint before the run**, not after.
- 2026-11-07 (prompt library U1): the design named `prompt_library/library_v1.json` as "a manifest
  in git", and the whitelist `.gitignore` dropped it; `git status --short` showed it missing
  before the first commit, so it was whitelisted then. A wait loop `until ! pgrep -f
  'build_l1.py --data-dir'` matched its own command line and never exited (≈ 7 min, killed).
  Rules: a design that names a new tracked non-`.py`/`.md` file whitelists it in the same unit;
  `pgrep -f` in a wait loop uses a bracketed pattern (`'[b]uild_l1'`), as Blocked item 1 already
  says for Stage 0.
- 2026-11-14 (C4 U3, A0 segment 4): the exit watcher was written as `until [ -f <exit> ] || ! kill
  -0 $(pgrep -f "c4_train train --arm A0")`, unbracketed, so it would have found itself and
  missed a kill without an exit file (the way segments 2 and 3 ended). Seen on reading it back,
  replaced by `while kill -0 <the trainer's python PID>` before it mattered. The rule above was
  in place and not followed; **a watcher waits on the trainer's PID**, not on a pattern.
- 2026-11-30 (C8′ U0): both rules above were in place and missed again. The design named a new
  guard `trackC_writeup/c8p_entries.json` without whitelisting it, so the registration commit's
  `git add` was refused (whitelisted then, before any KU was computed). And the lint ran after
  the freeze push (`814d2cc`), so two threshold-provenance warnings on `c8p_rules.py` can no longer
  be fixed without moving the hash now in P-SCH11's entry. No output was affected. Rule, again:
  **before the freeze commit, run `check.sh lint` and `git status --short --ignored` on every new
  path the design names.**
- 2026-11-30 (C8′ (m) U1 session): the 2026-11-09 instance again, by another route. #404 was rebased
  onto `main` after #403 merged (`17898c0`/`2b0eb7f` became `69c8844`/`ba5c6fa`, identical trees),
  while #405 still stacked on the old commits. After #404 merged, `main` was merged into #405's
  branch (`6992c7d`, on GitHub), and the duplicate commits' conflicts were settled on `main`'s side:
  `status-C.md` lost "C8′ (k) on one page" (82 lines), plus `LESSONS.md`, `docs/cost_log.md` and
  STATE lines. Tier 0 caught it only because a phase-card pointer dangled. Restored as the
  pre-merge tree (`696efd4`, `git diff 7711427` empty), the restore merged up the stack with no tree
  change. Rule: **rebasing a PR that others stack on means re-merging each upper branch locally
  the same session** (`scripts/merge_drops.py` after each), and STATE says "merge in order, no
  Update branch" while a stack is open.
- 2026-12-06: 34 PRs (#433–#466) stood stacked, one per unit. `main`'s required checks are
  *strict* (the branch must be up to date), so each merge meant an update and ≈ 13 min of CI
  before the next. The user called merging them "nearly intractable". They were folded into #467
  (the tip plus a merge of `main`), and the reviews stay on each old PR. Rule: **one PR per session
  (successive units as commits on one branch), never a long stack**; offer to fold any stack that grows.

**The rule now.** Target `main`; one coherent piece of work per PR; verify
with `git merge-base --is-ancestor`; worktree per task; fetch + recheck HEAD
before commit. After `git worktree add`, verify the very next file operation
actually landed under the worktree path before doing any more. Status: 📋 `CLAUDE.md`.

- 2026-12-07, #473 (`4399621`): `./scripts/check.sh > log; echo exit $?; …; git commit` committed and
  pushed a red check (STATE 2 bytes over its cap), the 5th time: redirecting check.sh's output to a log
  and echoing its exit code hides that `;` does not stop on failure. Fixed in the next commit. The
  `PreToolUse` hook (STATE Blocked, yours) would have refused it.
- 2026-12-14: #482 was merged (`72fc6076`, 16:46 on 12-13) with its head at `24d2dfe2`, so two commits made after it (`d3590405`, 16:06,
  CodeRabbit round 5's code fixes to `l2p.py` and `l2k.py`; `15603228`, 17:08, the re-run on them) never reached `main`, which held the old modules beside
  records the new ones made (`gh pr view 482 --json headRefOid` is the check; the commit time of `d3590405` precedes the merge, so it was
  committed but not pushed in time). The SessionStart hook's "MERGED WITHOUT ITS TIP" line caught it; both were cherry-picked clean onto a fresh branch (#483).
  Rule: **before telling the user a PR is ready, push the tip and read `headRefOid`; after they merge, run `git log origin/main..<branch>`**, and carry any remainder in a new PR the same day.
- 2026-12-17 (X19′, building rule 12): to diff two old file versions, Claude ran `git stash -q -- <paths>` on
  paths with no changes (nothing stashed) and then `git stash pop`, which popped the **only** entry in the
  shared stash list: another session's 12-03 `mutation-changepoint-scope`, onto `pyproject.toml`. Seen at once
  in `git status`; the entry was found among dangling commits (`git fsck`), checked against the diff, put back
  with `git stash store` and the file restored. Rule: **never `git stash` in a worktree to look at old versions;
  use `git show <rev>:<path>`. The stash list is shared by every worktree and session.**
- 2026-12-17 (decisions session, before 10:00), **the same slip again, hours after the rule above was written**: to run
  `check.sh` on the parent commit, Claude ran `git stash -q` on a clean tree and then `git stash pop`, popping the
  same `mutation-changepoint-scope` entry onto `pyproject.toml`; restored the same way (`git fsck`, matched diff,
  `git stash store`). The rule existed on the branch but was not in view: a rule in LESSONS does not stop a reflex.
  Same session, lesson 2's 09-24 pipe: `./scripts/check.sh | tail && git commit` committed `ffb7683c` over a
  CLAUDE.md line-cap error (fixed in `a5994640`). Every later commit captured `rc=$?` first.
- 2026-12-19 (X19h's freeze): **the pipe again**, a third form: `./scripts/check.sh 2>&1 | grep -E '^ERROR'; git fetch
  && git add … && git commit` printed a `json-writer` error and committed `f0c73a30` anyway (the `;` after the grep;
  the hazard line in STATE says "never `;`"). Pushed; fixed in the next commit (a `# json-writer:` mark on the
  preflight tool's input, which is not a record). Earlier commits this session used `check.sh >/dev/null && …`. Rule
  unchanged: **the commit is gated by `check.sh`'s own exit status; a display pipe is a separate command.**
- 2026-12-20 ((s3i)'s write-up, #492): the same again, with a pipe instead of a `;`: `check.sh | grep … | tail -3
  && git commit` committed and pushed `0c79c9f1` past a `startup-doc-cap` ERROR (STATE 8807 bytes against 8800), because
  `tail`'s status gated the commit. Fixed in the next commit. Form to use: `./scripts/check.sh > log 2>&1 && git commit
  …; tail log` (or `set -o pipefail`).

## 9. Token cost: reading to orient instead of working

**What happens.** Orienting meant reading `CLAUDE.md` → `PROJECT.md`'s resume
block → a handoff → a status file → a literature file: tens of thousands of
tokens before any work, and the files were too long to read carefully (lesson 1).
Our docs also mirror a verbose house style: bold-heavy paragraphs where a
table row would do, and results re-narrated in several places.

**The rule now.** `STATE.md` is the only startup read; everything else is
opened on demand. Numbers go in tables; one claim per line; a result is written
once and pointed to. Grep large files, don't read them. One session per unit
of work. Every unit's cost goes in `docs/cost_log.md` (`tools/session_cost.py`);
**a unit costing more than 2× the running median total context gets a line
saying why.** Status: 📋 + ✅ cap.
2026-09-22: `docs/index/` gives `PROJECT.md` and `POPPER_PLAN.md` a line-range
index (✅ `--check` in `check.sh`). `scripts/hooks/guard_large_read.py` refuses an
unbounded `Read` of any doc over 40 KB (✅ registered in `.claude/settings.json`,
PreToolUse matcher `Read`, 2026-12-04 on the user's decision of 2026-12-03, STATE Blocked 4;
observed live in a headless session in the worktree: an unbounded `Read` of `docs/ROADMAP.md` was
denied with the hook's message). #447's `/challenge-pr`: a 400-line cap is not a byte cap (400
lines of `docs/state_log.md` were 211 KB), so the requested window is now capped at 40 KB too, and
a test checks the wiring. Basis: `archive/docs/agent_context_scan_2026-09-22.md`.
2026-10-01 (#122, #123): `STATE.md` is within its 150-line cap but 31 kB, because
the "Current stage" cell is one ~10 kB line. The startup hook's output goes over
the harness's inline limit, gets persisted to a file, and the session reads it
2–3 times to see it (wrapper, wrapper again, then `Read` in chunks). The line cap
does not bound bytes. ⚠️ Fix not done: a byte cap in the tier-0 lint, and the
stage history moved to `status-1d.md`.
2026-10-02 (#131, and again in the candidates unit): a `Monitor` that emits one line per
finished passage turns a ~20 min batch into ~20 notifications. Each one is a call that
re-reads the whole context. #131's cost row already said "one watcher on each batch's end
would have done", and the next unit made the same choice. Rule: after checking the first
output by hand, watch only the batch's end and its failure signatures (`refusing`,
`Traceback`, `Killed`), not per-item progress.
2026-10-06 (#154, R7): the same again, a third time: a `Monitor` matching each step's last
passage gave 15 notifications over a 40-min batch, while the background `Bash` already notified
on exit. The rule lived only here, and this file is not read at startup. ⚠️ Candidate: one line in
`CLAUDE.md` "While working" ("one notification per batch: its exit").
2026-10-09 (#176, E1): a fourth time, ~20 per-step notifications over a 15-min GPU batch, 17.1M
context (3× the median). 2026-10-10: the candidate is in `CLAUDE.md`, and run-and-watch moves
off the main session altogether: the `runner` agent (Haiku, small fresh context) runs, checks the
first output, waits on exit only, fixes at most 3 mechanical bugs and escalates the rest. ✅
Second gap, found while building it: `session_cost.py` did not read subagent transcripts, so
every `/challenge-pr` was uncounted (one in session `6f6e18c3`: 26 Opus calls, 1.9M context).
It now follows `<session>/subagents/` and splits context by model.
2026-10-16 (A2 unit 3): a gate run was handed to `runner` before a change the design's fences
required (the `ln_from` merge) was made; the change edits a file the gate's code stamp hashes,
so the run was killed a few minutes in and relaunched. Before a stamped run: make every change the
unit owes to a hashed file first, then launch.
2026-10-18 (the user's check-in): `STATE.md` at 149 lines and 46 kB, so the start hook's output was
persisted to a file and read again; the 2026-10-01 fix (a byte cap) was never built. Over the cost
log, context re-read is 1.54B tokens against 7.6M of tool output (200×; 127k per call on average
from 2026-10-13, read from `docs/cost_log.md`). The byte cap and a
per-read attribution in `tools/session_cost.py` are now `docs/ROADMAP.md` §5 rows.
2026-12-02 (`claude/state-slim`): a third time, worse: `STATE.md` at 150 lines and **212 kB** (the
"Last updated" line alone 58k characters, an append-only diary inside one line; 143 decided Blocked
items kept with their full option text). The hook's output was cut to a preview, each session paid
≈ 55k tokens to start, and the preview warned that `./STATE.md` may lag. Six weeks as a ROADMAP row
did not build the cap; each unit's Stop step 1 ("overwrite what changed") prepended instead.
**Half fixed** here: history moved verbatim to `docs/state_log.md` (`tools/state_slim.py verify`
checks every removed span is in the log), STATE 44 kB (≈ 11k tokens, a fifth of the cost), and
`tools/lint_repo.py` rule 6 now caps bytes too, so `check.sh` fails the next prepend. ⚠️ **Not
fixed: the preview cut.** The hook's output was cut at 31 kB (2026-10-01) and 46 kB (2026-10-18),
so a cap above 31 kB still leaves the preview and the saved-file read (#413 review, finding 1); the
real cut-off is unmeasured (a throwaway session-start hook, STATE Blocked 196, the user's). Rule:
a cap must bound the quantity it exists for (here tokens and the cut), not a proxy the writer can
route around (lines).
2026-12-02 (#424, `/challenge-pr` finding 1): "cut at 31 kB" was STATE's size on a day a cut was
seen, not a cut-off; Claude Code's hooks docs put it at 10,000 characters, per hook. The digest was
first built to a 24 kB budget on the 31 kB figure, and today's 26.5 kB digest would still have been
cut. Rule: **an observed size that was cut is an upper bound on the limit, not the limit**; look up
the documented limit before designing to it.
2026-12-02 (`claude/cost-attrib`, the carry ranking's first use, in tokens after `/challenge-pr`
on #415): after the fixed context (21 % of the session's total), the top item was a probe of the
Bash output limit that printed 29 kB of filler (≈ 30k tokens, re-read by 73 calls, ≈ 2.2M of the
session's context), 2.2× the next item, a doc read. Rule: **probe a size limit with output you
discard** (`| wc -c`, or a file), never by printing the payload.
2026-12-03 (`claude/coloc-ties`, #439): `state_slim blocked --apply` moved a STATE line that
opened with the decided stub 205 and, chained by plain spaces, carried the open items 208 and 210;
the split knew only " · " and line starts, and the dry run's 100-character preview hid the tail.
Committed so (`e39e900`); restored after `/challenge-pr` on #439. Fixed: split after a closed
stub's ")* " too, and refuse a move whose text holds a 2–3 digit "NN. **" opener. Rule: **a tool
that moves text out of the handoff refuses an item it cannot bound, rather than moving too much.**
2026-12-07 (C8′ (s1)–(s2), #472): the cost row was first taken on the transcript named by the
background tasks' directory (`78d6c3a8…`), a 12-05 session, and returned #470's row to the digit
(subagents this session never spawned). This session's transcript was another id (the newest
`.jsonl` modified in the last minutes). Caught by the subagent line, not by a check. Rule: **take
the row from the newest-modified transcript and check its first timestamp is this session's start.**
If another session wrote last (CodeRabbit on #472), pick the transcript that holds a commit hash this
session just made: `grep -l <hash> ~/.claude/projects/<project>/*.jsonl`.

**Instance, 2026-12-09 ((s1′i), #477): one ROADMAP line read whole to anchor an edit.** `docs/ROADMAP.md`
§10 item 45 is a single line of ≈ 9k words; appending (s1′i)'s close to it, Claude read that line with
the Read tool (the Edit tool needs a prior Read) and paid for all of it. Rule: **find the anchor with
`grep -o '.\{0,60\}<anchor>.\{0,20\}'` (bounded optional context, so an anchor near a line's end is
found; CodeRabbit on #477), Read a short neighbouring line to satisfy the Edit tool, then Edit
on the anchor**; never Read a line longer than the edit needs.

## 10. Tangents: interesting findings that hijack the plan

**What happens.** A planned line item turns up something unplanned and
interesting; the session follows it; the plan and its handoff fall behind, and
the tangent's result lives only in prose.

**The rule now.** Triage every surprise the moment it appears:

| kind | test | action |
|---|---|---|
| **Defect** | could it make the current result wrong? | fix now; it blocks |
| **Confound** | does it change how the current item must be read? | attach to the current item as a check |
| **Discovery** | interesting, but the current item stands without it | park it: one line in the thread's handoff under "Parked", with *why*, *cost*, *which decision it could change* |

At each stage boundary, rank parked items by (chance it changes a decision) ÷
cost, and pull the top one or two into the plan. Status: 📋 `CLAUDE.md`.

**The same pattern one level up: phases.** 2026-10-10, named by the user ("we keep having
this problem of running through a phase and then finding a problem and then building a new
phase instead of just finishing the previous phase"). Phase 10 held for 1d; 1d paused while
Phase 10 re-read its definition; 1e opened and paused; each left Blocked and Parked items open
(over 20 Parked in `handoff-10.md`, 1e's U4 / U5, 1d's write-up), and Phase 10's own Stages 3–7
never ran. Rule: a phase or thread opens with an exit condition and a unit budget, closes out
(card, summary, every Parked item carried or dropped) before the next opens, and a mid-phase
idea goes into `docs/ROADMAP.md` (`CLAUDE.md` "Phases and tests"). Status: 📋.

- 2026-12-07, #473, C8′ (s2⁵), (s2⁶): each was parked at the previous unit's close as worth running
  "only if the saddle question is pursued", whose reading was by then the user's open question, and
  each was opened 3–5 minutes later; (s2⁶)'s gate was unreachable by a computation from stored numbers
  (expected Lanczos nodes in the window, 1.3–3.7 against a gate of 10). `/challenge-pr` round 3.
  Rule: **a Parked item conditioned on the user's open question stays parked until the user answers;
  a gate on a count is computed from what is already stored before the run is costed.**
- 2026-12-09, #477, C8′ (s1′i): the unit closed at its four-arm budget, then Claude wrote a fifth
  arm (a re-run, its own PR's "Worth challenging" item) into the trainer's table and launched it
  before `/challenge-pr` returned; the review caught both the budget overrun and the trainer's code
  hash moving off the one the four arms' records name. Stopped at update 260, code reverted
  (Blocked 229). #476's w6b differed: a review asked for it. Rule: **an arm the author thinks of
  after a unit closes is a Parked item until the user extends the budget, however cheap; and an
  edit to a trainer whose arms are already read goes in a new file, never its table.**

## 11. The author's own review cannot see what the author believes

**What happens.** A design is checked by the session that built it, which
re-reads it through the reasoning that produced it. Where that reasoning holds
a wrong premise, the check inherits it.

**Instances.**
- 2026-12-31 (X19t5 and stage C1, #498): **two post-hoc explanations written from the number that was at hand.**
  "Matched by loss, the two decays do not differ" compared only the last layer's rule word (both "holds") and parked
  a 6 CPU-h run to test it, though layer 2 in the same records differed without overlap (0.67–0.86 against
  0.02–0.21). "−c VᵀV is repulsive for every V" took the step-0 form for the trained one (the edit is −c V₀ᵀ in O).
  `/challenge-pr` (third pass) recomputed both from the records. Rule: **a post-hoc "no difference" reads every layer
  the records hold before it parks a run, and a mechanism stated for a trained network writes the trained term.**
- 2026-12-28/29 (early steps, `docs/EARLY_STEPS.md` §10): **a mechanism stated from a measure that could not see its
  rival, then a "correction" from a counterfactual built wrong.** "Without the tokens rearranging" came from the
  mean-removed energy, which sits at its floor and could not show it. The first test of "the mean alone" swapped the
  mean on a state **after** the final LayerNorm, made one false fall per prompt, and was written up as the mean not
  removing the falls, with a prediction "passing" on it. Seen only when the page drew which block fell. Rule: **apply
  X alone, at the point where X enters the computation, and read where the counted events are, not only their count.**
- 2026-12-27 (X19d's substitute reader, #495): its G4 says a bar-blind q gets no label; the reader withheld the
  main label and still printed the edit-alone words for it. `/code-review`, `/challenge-pr`, my check of the
  numbers and CodeRabbit's first pass read past it; CodeRabbit's second pass found it, before any arm was read,
  and the gate's own record has no blind q. My test of the blind case asserted the label only. Rule: **a refusal
  is tested on every word the reader prints for that row, not only its main one.**
- 2026-12-03 (CLAIM-B's and P-I1's pairing arm, `PROJECT.md` §3.99): #437 checked the arm's p
  against `p_from_null` over a statistic it rebuilt with the arm's own expression,
  `-np.mean(np.abs(...))`, so both dropped the same float-split ties and agreed. The module's
  comments had met summation-order noise once (step 54000) and fixed only its all-constant case.
  `P-I1`'s recorded p moved 0.8936 → 0.9545. Rule: **a reference for a statistic over
  permutations is computed in exact arithmetic (`fractions`) on tied inputs, not in the code's
  own floats; a copy that shares the arithmetic shares its defects.** Then the fixing session
  called the old p "anti-conservative" from its disagreement with the exact count, and used that
  to fix a registered gate's code without asking; `/challenge-pr` on #439 showed a permutation p
  is valid for any fixed function of the pairing (H0 rejection 0.030 both ways): the defect was
  order-dependence, and the fix only raises p, the same direction as Blocked 208. Rule: **"anti-
  conservative" is a claim about P(p ≤ α) under H0; measure that, not the gap to another p.**
- 2026-12-03 (the p-value copies, #437, `/challenge-pr` finding 1): #437 tested "the registered
  p-values outside `core.nulls`" from the list #434's review gave, which was a list of examples,
  and concluded "all four agree". The registry had two more (P-AB1, P-I3), and P-AB1 does not
  agree: it counts its observation twice. P-ST1's listed copy was a diagnostic its gate does not
  use. Rule: **a coverage claim ("every X") traces X from its source (here, `claims/registry.json`'s
  active entries to each adjudicated line), not from a reviewer's or a doc's examples.**
- 2026-12-03 (`core/nulls.py` under mutation testing, #434, `/challenge-pr` finding 1): to kill
  the two-sided branch's mutants, #434 pinned `p_from_null(..., "two-sided")`'s output on a
  five-draw null. The function centred on the draws' median, which is not exchangeable with the
  observation, so it was anti-conservative (P(p ≤ 0.2) = 0.29 at n = 4). The test froze that as
  correct, and its author saw nothing wrong, because a mutation test asks "does the suite notice a
  change?", not "is the current output right?". Rule: **before a test pins a statistical
  function's output, check the guarantee its docstring claims (here, validity under
  exchangeability) on a case where the answer is known; pin that, not the value it happens to
  return.** (`tools/math_checks/two_sided_centre.py`; fixed in `claude/nulls-two-sided`.)
- 2026-12-02 (C8's numbers, #430, `/challenge-pr` finding 1): #428 and #429 described the late
  rise as "more after larger overshoots", from B_K↑ 0.37 > BKM, BKX ≈ 0.17 > BKL 0.06. But BKM,
  BKX and BKL are the same size, so the second step is early against late, not size. Two reviews
  read past it, and it surfaced only when a claim had to name which keys it compares. Rule:
  **an ordering across arms names the one factor that varies between each adjacent pair; when the
  wording is put into a claim, it is split by factor.**
- 2026-12-02 (C8′'s close-out, #429, `/challenge-pr` finding 1): on the user's "continue on
  whatever's next", Claude took Blocked 199 (a) and marked 199 decided. But 199 said the
  paper's word ("timing or age" against the rule's "timing") was the user's to settle, and
  CLAUDE.md gives the user every disagreement. Claude believed (a) was right after #428's review,
  so taking it felt like following the recommendation, not like settling a dispute. Rule: **a
  delegation ("continue", "keep working") covers what to work on next, never a choice the item
  itself reserves for the user; such a remnant stays open in Blocked, and the work proceeds
  worded as the recommendation, with the alternative written beside it.**
- 2026-12-06 (S4′ U1): on "continue from state, work for 3hrs", Claude began marking S4′'s
  design frozen on Blocked 224 as recommended. #461 had frozen a design that way, which made it
  look routine. The auto-mode classifier refused the edit. Blocked 224 is the freeze itself, the
  user's, and 12 GPU runs hang on it. Rule, extending the one above: **a design freeze that is a
  Blocked item is not taken on delegation; build what needs no decision (the harness, dry runs,
  known answers) and train nothing on the unfrozen choices.**
- 2026-12-06 (S4′ U1a, the full-grid dry run): a background chain waited for its first part with
  `until ! pgrep -f 's4p dryrun --part 0/2'`. The chain's own shell command line contains that
  string, so `pgrep` always matched itself and the wait never ended. The run finished at 06:53;
  the reading pass was found unstarted about 2 h later, when the user asked. Rule: **wait on a
  PID (`wait $pid`, or `pgrep` on a pattern the waiting command cannot contain, e.g. `[s]4p`),
  and give the waiter a timeout that reports.** STATE's hazards already carry the bracket trick
  (Blocked 1, 2026-09-24); it was not used.
- 2026-11-23 (C4′ (e)+(g) U0, #366, `/challenge-pr` findings 1, 2): the design's control for
  ablating induction heads drew "20 random sets of 4, layer-matched, from heads with score < 0.2"
  without opening the head records. Those records were on disk. A0 had one such set, and three of
  its four heads were F's induction heads; A0′ had none; F′ has five heads ≥ 0.5, not four. The same
  design named R (the mean's dilution) a third writer beside attention and the MLP, though R moves
  only when they write. Cost: none; both fixed before the freeze. Rule: **a control drawn from a
  pool is drawn once by hand from the real records before the design names it**, and every term
  of an exact split is asked "can it be non-zero without the others?" before it gets a cause's name.
  The same design also said `layernorm_to_sphere` centres the coordinates. It is a plain L2
  normalisation, as the function's one line shows. The reviewer missed it too, and U1 found it
  while writing "as U1 runs it", before any output. Rule: **a design that names a function's
  behaviour quotes its body**.
- 2026-11-22 (C4′ (c) U3, #364, `/challenge-pr` findings 1, 2): the write-up called the
  replicate's V reading "a one-step reading" and C4's "neither" stable. The record says the
  reverse: R3′ survives a one-step move of either arm, and C4's 24 sits at the band's edge.
  The same write-up softened nothing on L7's thin miss, but left out that L10 (b)'s hold rests on
  factors ≤ 1.32 from 1500 on. Rule: **a robustness word ("one-step", "thin") is checked by
  moving each input one grid step, and a hold is described as thinly as a miss.**
- 2026-11-02, T5 U3's split, the batch (#305, `/challenge-pr` findings 1, 2): the write-up called
  the MLP write's pooled mean "the MLPs' token-constant write" and read "the constant writes are
  equal in size at the end states" from it. On summed components every path counts only through
  token averages, so the label claimed what the statistic cannot see. A post hoc token-constancy
  measure showed only 0.06–0.15 of `-32m`'s MLP write lies in its mean. "No path changes abruptly
  at a count's stop" was also read on shares while the frozen "reported" row asked for sizes, which
  show the MLP mean growing fastest into the uncentred stop. Rule: a path's name says what its
  statistic measures (here "pooled mean"); every number the design's "reported" row lists is in
  the write-up before a reading is stated.
- 2026-10-14, Track A A1a re-gate (#203, `/challenge-pr` finding 1): the write-up read "G4 fails at
  blocks 20–22" as the reading's error there and recommended re-planting the start cosine. The
  sweep runs all 23 planted steps through one frame; the reading takes one step per block's frame
  and sums. The author never set the gate's statistic beside `block_steps`. Also miscounted (2,592
  gated cells for 2,484; "6 of 7" orthogonal for 7 of 7). Rule: before reading a gate's failure,
  write the reading's statistic and the gate's side by side; counts come from the record by code.
- 2026-10-10, Phase 10 F13r (#188, `/challenge-pr`): the write-up was drafted from a compact grid
  the author printed for f, and it called 2000 L1–8 *unclear* though the report's cls column read
  *carries* there (and at 512). It also measured the linear statistics' shrink against the binned
  `S_c4`, a different estimator, so "keeps its size" in L1–8 was partly the switch. Rule: the
  write-up quotes every reading the report prints for a cell, not the subset the author looked
  at, and a shrink is measured against a reference computed by the same estimator.
- 2026-10-06, Phase 10 R7 (#154, `/challenge-pr`): the rule computed three yardsticks (each
  group's own floor, the fixed bar 0.5, and the chance level as a count) and the headline gave the
  own floor's label, "mixed", as the result. On the fixed bar the same records read "context", and
  the own-floor share was lifted by floors below chance (68–91 % of them token-alone). The author
  had chosen the own floor for comparability with "moves" and read the rest as "beside". Rule: when
  a result's label changes across the yardsticks computed beside it, the headline gives the range,
  not the primary's label.
- 2026-10-06, Phase 10 R6w (#152, `/challenge-pr`): the headline said the drift "happens inside
  groups that persist". For statistics measured in each step's own layer 0, a shift shared by
  every group lands wholly in "within", because the entry and exit terms compare groups at the
  same step. So the result was "not replacement", not "lineage carries it". The same review found
  that the first output recorded the rule commit as its git while the runner was uncommitted.
  Rule: ask what a decomposition reads under "everything moved together"; record a dirty flag
  beside git.
- 2026-10-05, Phase 10 R6: the matcher's rule named 0 → 2 **and 2 → 4** as its no-learning
  floor ("weights barely move"), but R0's own table, read for that same rule, shows c1 at
  997 → 903 across 2 → 4; the run gave c2a stable 0.86 there. Caught at reading, before any
  claim rested on it; the rule now says only 0 → 2. Rule: a "nothing changes here" premise in
  a design is checked against a number already on record before it is written, not assumed
  from step size (`status-10.md` §1.20).
- 2026-10-05, Phase 10 R3: the author found that A0's flip was two tokens, then read the
  definition's leftover corrected gap as "a residual that persists, mostly on learned groups".
  The mask correction divides out uniform attention only, and the definition's members sit
  earlier than the rest, so a trained model's recency is left in the "corrected" gap: within
  position bins it is gone from 32000, and the learned groups' +0.18 goes to −0.05.
  `/challenge-pr` on #148 caught it. Rule: a "corrected" statistic is corrected only for the
  baseline it divides by; when the populations differ in the corrected axis (position bias ≠ 0),
  compare them inside bins of it before reading a residual (`status-10.md` §1.17).
- 2026-10-05, Phase 10 R2: the author read F1's labels going from "negative" (c0) to "none"
  (c3) at 1000–54000 as "the late tail goes". The label is a p-value and c3's records hold a
  fifth of c0's members (median 50 against 252); the effect sizes were the same (−0.02 to −0.13
  against −0.01 to −0.15). `/challenge-pr` on #147 caught it from the records. Rule: when a
  column changes the sample size, compare effect sizes before reading a significance label's
  change as an effect's (`status-10.md` §1.16).
- 2026-10-05, #142 (1d unit 4): the pass rule compared trained against step 0
  (seed 0's learned-content count above every step-0 init's), and the write-up
  read its pass as "the definition (moves ∧ learned) finds known content". The
  review recomputed content share by filter: learned 0.73 vs not learned 0.72;
  training supplies the content (0.72 vs 0.02 at step 0), not the filter. The
  rule was fixed before the run and could not separate the two. Rule: a pass
  says what its comparison compares; a conjunction's claim about one term needs
  that term against its complement (the ablation, minutes on stored records).
- 2026-10-02, #131 (1d unit 2's first check), two premises `/challenge-pr` broke:
  (1) the power reading ranked real inits against 40 re-inits and held-out ones
  against 30, then compared their outer-10 % shares, whose tie-driven baselines
  differ (0.098 vs 0.13); the write-up called it "the stronger evidence, and it
  agrees". Ranked against the same 30, real runs 0.08–0.17 against ~0.13:
  consistent, not tight. The analysis was an unsaved script, so nobody could
  re-run it; it is now `arch_null.power`. (2) The re-inits were float32 while
  every real init is float16-valued (`pythia-410m`'s float32 `step0` included);
  the session had read that checkpoint's dtype and checked only that it said
  float32. Rule: a comparison of rates states that both sides share the reference
  set; an "init matches init" claim checks precision, not just σ.
- 2026-09-30, #117's mutation accept list: 4 of 22 "equivalent" survivors
  were killable (`/challenge-pr`). One reason called `average`'s alpha check
  redundant; it is the only guard on the early return for an infinite
  e-value. Each reason had been argued, not run. Running every remaining
  reason's boundary against the live mutant (`MUTANT_UNDER_TEST`) killed 2
  more and turned 10 into "accepted, not equivalent", each naming the input
  that tells them apart. Rule: **an equivalence reason names the probe that
  was run**, and the list is keyed on the code the reason rests on
  (`tools/mutation_check.py`, `context`). The next round (`/challenge-pr` on
  #119) repeated the pattern: #119 said a changed registry alpha makes every
  stored decision fail `--verify`, and it does so only where a decision
  flips. The probe that would have shown it was one line.
- 2026-09-25, #95: I found Stage 0 bit-identical to the WDS backfill and
  wrote that §3's floor was "between the pilot and today", with "sensitivity or
  toolchain" parked as open. The evidence was already on disk: at steps 0–1000
  the two sweeps' activations differ by ≤ 2.5e-7 and partitions still differ,
  and §2's backfill had matched the pilot's labels with today's code.
  `/challenge-pr` caught it. I had looked only at the largest gap (8e-5, at
  step 143000) and not at the gap per step. Rule: before calling an
  explanation open, split the evidence by the variable it depends on.
- 2026-09-22, #67: the Stage 0 driver said a deadline kill re-runs only "its
  unfinished prompts". `run_1` writes `pair_agreement.json` once, after the
  whole invocation, so a kill threw away up to a checkpoint's worth (~1.4 h)
  of finished runs and left orphan directories matching the hash and sha. The
  author's gate was green; a fresh-context `/challenge-pr` found it on its
  first run, `file:line` included.
- 2026-09-26, 1d item (3): the same shape again, before any review could see
  it. `attention_null.py` collected every layer-record in `pool.map` and wrote
  once at the end; the user stopped the run after 3 h and all of it was lost.
  The #67 instance was in this file. Rule: any batch over ~10 min writes each
  finished unit as it lands and resumes from them, before its first launch
  (fixed: per-record parts, `imap_unordered`).
- 2026-09-29, 1d long prompts: the third time. The fix went into
  `attention_null.py` only; `gaussian_null.py` (built the same day) and
  `beta_refit.py` kept an all-or-nothing `pool.map` / `ex.map`, and Claude
  launched both at 2048 tokens (hours each) without checking them against
  the rule above. A shutdown then cost ~5 h of the Gaussian null and ~4 h of
  β. The estimate that made it seem safe was one record at one layer on a
  lightly loaded box (~2 h forecast; the run was on course for ~9 h). Rule
  addition: before launching a batch, grep its driver for `pool.map` /
  `ex.map` / a single write at the end; a fix to one driver is applied to
  every driver with the same shape (fixed here: both, per-record parts).
- 2026-09-30, 1d long prompts: resumable is not running. The chain was
  launched 2026-09-29 20:45 with nothing holding the box awake; KDE's idle
  suspend took it at 21:20 and it woke at 05:16: ~8 h of a ~18 h chain lost
  (45 of 600 records done by morning), and the 2026-09-23 instance (lesson 1)
  had already shown this box suspends under load. Rule addition: a batch
  expected to outlive the user's attention runs under
  `systemd-inhibit --what=sleep:idle` (here attached afterwards to the
  chain's PID with `tail --pid=<pid> -f /dev/null`, so it ends with the chain).
- 2026-10-21, S1 unit 2's re-gate: briefed to the `runner`, whose detached-run template had no
  inhibit, so the rule above never reached it; the box suspended 21:13–05:14. The runner read
  8.5 h of wall clock as a slow GPU and escalated; the author killed a healthy job (~30 min of
  compute lost) before checking `journalctl`. The same run also broke the per-unit-write rule
  above: `regate` writes nothing until every band is drawn (left running under the inhibit;
  `r1` was made to write and resume per step before its launch). Rule addition: the inhibit is
  in `.claude/agents/runner.md`'s template, and an overrun is checked against a suspend first.
- 2026-10-17, A2 unit 5: a "quick" synthetic dry check run on the GPU without the inhibit
  reported 40,283 s; the box had suspended mid-check. The rule above was read as "batches";
  it applies to **every** GPU call that can outlive a glance, dry runs included.
- 2026-09-30, #118: the author read "long − v1" as the length effect and
  quoted "L17–23 falls ~40 % in every prompt" for Blocked 9. `/challenge-pr`
  saw that the long fit adds pairs at offsets v1 never had (28–78 %). On v1's
  offsets the paired fall went from −0.49 to −0.17, and the headline from 2.80
  to 3.12 (v1 3.16). The "~40 %" was also a ratio of medians, not the paired
  change. The same review found `status-1d.md` saying `beta_refit` resumed
  only on matching settings, which it never checked. Rule: when a comparison
  changes n, name every other thing that changes with n (here the offset
  range, and in the Gaussian null the power) and hold it fixed before
  quoting the difference as length.
- 2026-09-24, #85: dropping the dependency hashes, the author wrote that a
  correction "reaches a reader through its own `## Corrections received`",
  though no rule puts a line there. The evidence also could not bear on the
  question: "the hashes caught none of Phase 1's 7 corrections" is true by
  construction, because Phase 1 depends on nothing. The user settled a
  binary question (hash the whole file or nothing) without being offered the
  middle option: hash only the Corrections section. `/challenge-pr` found
  all three. #85 had already merged by then, so the fix went into a follow-up PR.
- 2026-09-24, #91: the author parked "is the carrying capacity a repeat count?"
  as needing a pass over Phase 1's data, and called it "a competing reading".
  `max_alive` is the maximum over layers of the per-layer count that #91's
  own record stored, and 20 lines of reading it answered the question (it peaks
  at the embedding in 92 of 133 runs). The author also read `repeated_tokens`
  as evidence against, when it is a different mechanism. Before parking a
  test, check whether the data already written answers it.
- 2026-09-25, #96: the author wrote "every quoted cell is within 0.005" when
  the pilot lacks two of the quoted steps. "3 103 / 3 120 agree" also hid
  that 96% of run-layers were bit-identical, so the count mostly measured
  sameness. The reviewer's own step-32 count ("8 of 25 layers") was wrong
  too, and re-running it gave 29 run-layers in 16. A "holds" claim should
  state what it was compared on. Check a reviewer's numbers before quoting them.
- 2026-09-25, #97: the author called the pilot's below-baseline `Z` to ~7000
  "new". The WDS record's 1000–8000 rows, printed in the author's own
  comparison table, already showed it; §1.4's table had left those rows out,
  and the author compared against the doc, not the record. The same PR repeated
  #96's mistake: per-unit agreement counted identical cells. Before calling a
  result new, check the earlier *record*, not the earlier write-up.
- 2026-09-25, #99: the literature scan recommended "normalise stability by its
  null" as the textbook fix without trying it on the smoke run's stored
  candidates, which were already on disk. The reviewer did try it: the ratio is
  infinite where the null mean is 0, and it moved k to the grid's other end. A
  remedy taken from the literature gets checked against the data already in hand
  before it is recommended.
- Before `/challenge-pr` existed, the 2026-09-12 merge was 51 commits with no
  second reader at all (why the PR-size rule exists).
- 2026-09-25 (#101): the drift write-up said "the stable families are all
  coarse" from memory of the smoke run, and "tuned HDBSCAN carried the
  collapse" from one weight moving. The reviewer read the stored picks
  (agglomerative k median 162), and a swap test showed no single family moves
  it. A mechanism claim about a record gets its swap or ablation run before
  it is written down.
- 2026-09-25 (#102), the next unit: the matched-k write-up named the mechanism
  "methods that hang on distance order" from a check that only *located* the
  disagreements (in near-tie pairs, which is where every co-membership on that
  prompt sits anyway: the base rate). It read "k-means never moves" without a
  seed control. The PR's own "Worth challenging" said no intervention had been
  run. The reviewer ran the cheapest one, float64 distances, and the drift
  vanished: float32 cancellation in `1 - x·y`, upstream of every method. When
  the PR's own caveat names a missing intervention that costs minutes, run it
  before opening the PR.
- 2026-09-28 (#108): the write-up read "beats null A" as content evidence
  while its own step-0 row beat A too (59/161, 148/161 deduped): the negative
  control had failed and was written up as "nothing but position". It also
  called A "at level" from a calibration that is A against itself, and
  counted only Q's upper tail. When the negative control beats a null, the
  null is the finding.
- 2026-09-29 (#110): the β refit recommended 5.8, the median over heads with
  partial R² ≥ 0.05. With one regressor left, partial R² is `β̂²·Σs̃²/Σỹ²`
  and `Σs̃²` is shared within a layer, so the floor selected on |β̂|: the
  floored medians were truncation. The write-up read the arithmetic as two
  findings (steeper kernel heads, steadier depth profile), and "step 0 fails
  0.05" was one head below the cut. The PR's own "Worth challenging" named
  the floor without writing out what partial R² is made of. Before
  selecting units on a fit statistic, write the statistic in terms of the
  estimate; if the estimate is in it, the selection is on the outcome.
- 2026-10-01 (#124, reading list): the count of already-cited ids came from
  a script and was right; the "where" table beside it was typed from memory
  of an earlier grep and named the wrong file for 5 ids. Two rows set
  constant-free scalings (√β, `n^{2/(d−1)}`) next to measured numbers. A
  review found both. Generate a cross-reference table from the grep that
  produced its count, and put no number from an unread paper beside a
  measurement.
- 2026-10-02 (#129): the design said the long-prompt continuations were "long
  enough for 1000 tokens" without opening `provenance.json` (`sullivan_ballou`'s
  is 550). It also cited a 0.5 Jaccard bar as "the identity control's recall",
  which was 0.39. Both were written from memory of a file. A claim about a
  committed file's contents gets checked against the file in the same session
  it is written.
- 2026-10-04 (#137): Blocked 17's continuity rule was checked before the run only
  for what it was meant to fix (the synthetic's found scales on seeds 2–11: 8 of
  10). The same seen seeds' Gaussian clouds give 29 of 50 plateaus without (b)
  under it (0 under the old rule), so (b) became the only guard against false
  structure; nobody looked, though the design reports that reading, and the user
  chose without it. `/challenge-pr` found it. Rule: a rule change is replayed on
  the seen seeds for **every** reported reading, the negatives included, before
  the options table goes to the user.
- 2026-10-05 (#141): the trained reading found 1 plateau in 1,680 clouds, and a
  scratch script counting runs of admissible points (with no breakdown of which
  condition failed) led the write-up to "the grid is why", which then shaped Blocked
  21's options. `/challenge-pr` broke it down per point: the window's middle point (r ≈
  0.9) fails because the re-inits match the trained clouds there, not because of
  resolution. Rule: a diagnosis of *why* an instrument found nothing comes from a
  committed per-condition breakdown (here `scale_real diagnose`), not from a count of
  what passed.
- 2026-10-07, #157: one GPU-against-CPU pair at 2,048 tokens (7.2e-5) was written up as
  "~10× the 512-token gap", i.e. caused by length, and put into `compute_profile.md`.
  `/challenge-pr` asked whether it was length; all 8 pairs split by position quarter show
  the gap is step 143000's deep layers at every position (up to 1.8e-4) and absent at
  step 0. Rule: a cause named for a measurement is checked on the split that would
  separate it (here position), not inferred from one pair.
- 2026-10-08, R8x (#163, `/challenge-pr`): the write-up behind recommending (a) said "the
  drop's size is resolved" when the bootstrap intervals were 5–21 % (only its existence was),
  and "not one passage" when dropping `camus_letranger` lifts 128 over the bar. It also left
  out the pooled 64–1000 keep (0.905, which clears 0.90). Each slip leaned toward the
  recommendation already in `STATE.md`. Rule: a sentence supporting a recommendation states
  its interval, and the strongest number against it (here the pooled window) goes beside
  the verdict before the PR opens.
- 2026-10-21, S2 unit 1 (#247, `/challenge-pr`): Blocked 87's recommended option drew arm a's
  controls at 1.5–3× its size "as the fallback says", without checking that a control can be
  built there with both norms matched; for arm a it cannot (‖control‖ ≤ 1.73 ‖K‖ against 2.04),
  its feasible rungs flip or shrink the head, the interpolated label had no null, and the option
  was the one that could turn 8000's arm-a V into a reading. The reason given against the
  alternative ("it changes the controls after seeing 8000") applied to it too. Withdrawn before
  the user decided. Rule: **an option offered to the user is checked to be constructible with
  the design's own definitions (one draw, one head), and the argument against each alternative
  is tried against the recommended one.**
- 2026-12-02 (#425, finding 1): Claude saw that P-SCH1–12 name `H-RESIST` while its ledger holds
  only `P-A5`, called it a gap, and opened Blocked 198, a decision for the user. Each entry's
  `evaluable: "measurement"` field and `claims/EVALUABILITY.md` already said that such entries
  never enter an e-process. 198 was withdrawn within the hour. Rule: **before calling two files
  inconsistent, read the field and the generated file that explain the relation**; a fresh
  reviewer found it in one pass because it had no story to protect.

**The rule now.** Every PR gets `/challenge-pr` (fresh context, intent and
design, not lines) and the author answers each finding on the PR; the user
settles disagreements. Status: 📋 `CLAUDE.md` Stop step 9 (lands with #68).

- 2026-10-09 (E1m, `design-10.md` "E1m"): the reading function counted a *leans pulls* E1 label as
  "E1's pull" where the rule said *pulls together*; found when the reading table first printed,
  and fixed to the rule's letter before anything was quoted. The rule was also silent on *leans*
  (E1's rule had been silent on 1e's mixed windows): the report marks both. Rule: write the
  reading's code from the rule's sentences one at a time, and list in the rule which labels it
  does not name. Also this unit: a causal-view test planted a clustered group, so a pull towards
  *later* members legitimately scored > 0 (earlier members point the same way); the test, not the
  code, was wrong, and was replaced by one that changes the invisible rows. And one tracked doc
  (`status-10.md`, number fixes) was rewritten through a `python` heredoc against `CLAUDE.md`
  "While working" (use Edit); the rule exists for the re-inject cost.
  Again 2026-10-25 (B7 unit 0): `lit-B.md`'s B7 section appended with a `cat >>` heredoc.
  Again 2026-10-30 (T5 U0): `lit-T.md` §4 appended with `cat >>`, and three one-line ROADMAP /
  STATE replacements done in `python`; the same scan-append slip as B7 unit 0, so the trigger is
  "append a scan section", where the Edit tool needs a Read of the file's tail first.
  Again 2026-11-07 (T5′ U0): two ROADMAP replacements done in `python` to skip reading a
  long row first; the scan append used Edit this time. The trigger is now "a long table row".
  Again 2026-11-16 (training symmetry §9): §9 appended to `MATH_TRAINING_SYMMETRY.md` with
  `cat >>`; the next seven Edits to it then failed as "modified since read" and cost a round.
  The trigger was again "append a new section"; the cost this time was direct, not only re-injection.
- 2026-10-17, A2's close-out (#216's text, found while writing the one page): unit 5 wrote "1e's
  ≤ 0.05 holds to 1000 and fails in 17 of 24 blocks from 8000" and STATE carried it. A2's share
  is the sink's per-token norm over the update's per-token norm; 1e's is the sink's projection on
  the block's *shared* (mean) update (`u2_attn.shares`). Same name, different quantity; neither
  the author nor `/challenge-pr` on #216 opened 1e's code. Rule: a sentence that says an earlier
  phase's number "holds" or "fails" names both definitions, or it is not a correction.
- 2026-10-17, B2's freeze (found writing unit 1's code, before any output): `design-B2.md` put
  C1–C4 in "B2a's LN1 frame" with `M_0 = diag(g) C W_Qᵀ W_K C diag(g) / √64`, after the author
  and `/challenge-pr` on #218 (whose finding 4 made that frame primary) had both read it. B2a's
  tokens are LN1's rows with the gain in, and its logit is `yᵀ W_Qᵀ W_K y′ / √64`, so the formula
  applied the gain twice and set V and M_0 in different frames. Neither review opened
  `b2a.head_logits`. Rule: a design that reuses another unit's frame writes each matrix by
  reading that unit's code, not its prose.
- 2026-10-18, B2 unit 2 (found by `/challenge-pr` on #221, finding 4): the PR called the low-rank
  `c5_row` "exact up to eigenvector phase" against the dense `classify_ov_row`, from a check on 14
  heads and planted rows. The two differ whenever V has no eigenvalue with positive real part
  (the top is then one of the d − 64 zeros): 237 of 384 heads at 1000, so most of C5's
  "unclassified" rise. The 14 checked heads never met the case. Rule: before calling a rewrite
  equal to the original, list the branches where the original's answer is set by a degenerate
  value (ties, zeros, noise) and count how many inputs reach them.
- 2026-10-18, B2 close-out (found by `/challenge-pr` on #222, finding 1): the list carried to B4 as
  "every head that reads `L5H2`'s write space" came from `b2_show`'s table, which ranks only the
  members' layers. Over all 18 layers after 5, `L9H0` is 5th (27× chance) and `L6H3` 9×. Neither
  was listed; `L9H0` is also outside 7d's causal top 10, so it is the contrast B4 needs. Rule: a
  list labelled "every" or "all" is produced over the whole population, never copied from a view
  scoped to the members.
- 2026-10-19, B3 units 2 and 2b (found by `/challenge-pr` on the 2b commit, findings 2–3): #228's
  first review read ℓ ≈ 2.0 at `resid_pre` 7 as "most of the cone is in place after block 6"; the
  author took it, recommended Blocked 69 (c) on it, and 2b's first write-up said "later layers
  rebuild the cone". ℓ is a log ratio: the partner's σ there is 8 % of its final size, so nothing
  was in place and nothing was rebuilt. The same blindness put `L6H0`'s Δℓ (the neighbours rising)
  down as a route, and hid that half of L1's 0.54 is the neighbours' side. Both sides were on
  disk the whole time. Rule: a ratio statistic is read beside its numerator and denominator
  before any sentence about size, place or route; a Δ of a ratio says which side moved.
- 2026-10-19, B3 unit 2b and close-out (found by `/challenge-pr` on #230, finding 4): the
  per-block table is indexed by `resid_pre` b, block b − 1's output, and 2b's prose turned it into
  blocks one late ("flat through block 16, then 17–23"; the blocks are 6–8, 10–11, then 16–23);
  the close-out copied it into the card, ROADMAP's B4 row and `PROJECT.md`. #228's finding 1 was
  the same slip on the same table. Rule: a sentence naming blocks from a `resid_pre` table writes
  the subtraction out once (`resid_pre` b → block b − 1) beside the first block it names.
- 2026-10-22, S2 unit 2 (found at the next session's start): CodeRabbit posted two findings on
  #248 at 21:09Z, six minutes before the `/challenge-pr` answers were pushed, and the session ended
  with both unanswered. One was real: G3′'s base check sat inside `if not ps.has("g3p_base")`, so a
  resumed gates pass skipped it and `gate-read` never checked it (no recorded number reached it:
  `base_D` ≤ 1.6e-6). Rule: before the Stop protocol's last report, list the PR's inline review
  comments (`gh api repos/<repo>/pulls/<N>/comments`) and answer each; a refusal check runs on the
  stored record, not only on the branch that computes it.
- 2026-10-22, S2 unit 4 (found by `/challenge-pr` on #250, findings 1 and 3): the design chose m = 2
  from a scratch script outside the repo, and the write-up said bS's top 2 per head "are about
  half" of the pairs that lean into S. The committed records said the reverse: bS holds 84–94 % of
  them, but half of bS is filler, and 102–163 heads have none, so the null holds there by
  construction. When the scratch check was rerun as tracked code, it found a fact the scratch had
  missed: m = 1 would have been refused at every step. Rule: a number that justifies a design
  choice comes from a tracked command with its record's sha; a sentence about a selection's
  purity is read off the record in both directions (what share of the selection passes, what
  share of the passing is selected).
- 2026-10-22, C2 unit 0 (found by `/challenge-pr` on #252, findings 1 and 3): the design's
  opening sentence, the card's question and the generated phase table said the energy is
  "non-increasing in depth"; the repo counts a *drop* as a violation (`core/metrics.py`
  `energy_violation_severity`) and the oracle test expects a rise, so the paper's first line would
  have stated the prediction backwards. The same design quoted "≤ 8" step-0 violations, a bound
  its source gives for steps 0–4 (step 0's is 1–6). Both were written from memory of the one-pages,
  not from the definition or the record. Rule: a write-up's statement of the theory's prediction is
  checked against the code that counts its violations; a quoted bound names the steps it covers.
- 2026-10-22, C2 unit 2 (found by `/challenge-pr` on #254, finding 1): the render step checked
  that every printed number came from its record, and §5 still said "E8 (1000) < E3 = E4 = E10
  (1000)". The order was copied from A3's `reading.order`, which had placed E8 by its other date
  (512, from its peak) without printing it. The number was right and the "<" between two numbers
  was wrong, and no check looked at the "<". Rule: a rendered draft also checks what its sentences
  assert (orders, "every", "none", margins) against the same table (`numbers.CLAIMS`), and an
  order copied from a record is written with the date that placed each row.
- 2026-10-23, C2 unit 5 (the fresh-context referee read, `trackC_writeup/referee-C2.md`): six
  `/challenge-pr` rounds, each on one unit's diff, had passed the draft. A reader given only the
  draft found 9 major and 27 minor points. Among them: E₁'s first-order term is exactly ½‖m‖², the
  anisotropy the paper treats as a separate control, and no section said so. §1 called one-step
  gaps "after/before" while §5 counted them "aligned". "Nine other measured changes" did not
  match the table's rows. "The second energy agrees" hid that it differs on 2 of 9 seeds. Internal
  labels (tier 1, A3, v1, G3′) were never defined. Each passed review because each reviewer saw a
  diff in the context of its unit, not the whole document a stranger reads. Rule: a document
  meant for outside readers gets a whole-document read with no project context before it is
  called complete, and the statistic's simplest expansion is written down before the paper says
  what is new about it. The answers then repeated a stale belief: the draft said the ‖m‖² term
  was "not read", but unit 3s had read its layer profile on every seed (post hoc, in prose only,
  never saved as a record). `/challenge-pr` on #260 caught it. Rule: before answering "not
  measured", grep the phase's status file for the quantity; a post-hoc reading quoted in prose is
  saved as a record the same unit, or it gets lost.
- 2026-10-23, C2 unit 5b (follow-on to the instance above): the share of each E₁ drop that the
  mean's term carries was exact arithmetic on fields saved at unit 3 (`e1` and `cos` per state).
  Four units of text said "not measured", and the referee read listed it as a run past budget.
  One script with no forward pass read it: the mean's term is most of every drop at the break, and
  the abstract changed. Rule: when the statistic has an exact decomposition and the records hold
  its parts, the split is computed in the unit that first reads the statistic, before any sentence
  says how much one part carries.
- 2026-10-23, C2 unit 5b (found by `/challenge-pr` on #261, finding 1): the frozen reading R6 (a)
  compared "‖m‖² falls at every drop" with the share of *all* transitions at which ‖m‖² falls
  (0.20–0.35). Most transitions are rises of E₁, so the comparison was selection on the outcome:
  E₁ and ‖m‖² move together at 0.96–1.00 of transitions at every step. The draft first presented
  a property of E₁ everywhere along training as a property of the break. Rule: a conditional
  share ("X at every Y") is set beside the same share conditioned on not-Y, or on Y's complement
  of the same kind (here, rises), never beside the unconditional rate.
- 2026-10-25, B7 unit 0 (found by `/challenge-pr` on #271, finding 1, before any real value): the
  proposed design matched each head to the best of 16 next-layer heads on the prompts it read,
  and set it against an offset-profile null pooled over all positions. Both errors lean the same
  way: on a pure reshuffle P sat 40 % above chance and N0 at half of it, so every cell would have
  read "persistence beyond position". The design said "every null takes the same max" and N0 did
  not. Its own gate arm had an absolute tolerance (0.02) 2× the null's size, so it would have
  passed. Rule: a null is simulated at the real design points before the design is proposed,
  and a tolerance is stated relative to the null's size.
- 2026-10-25, B7 close (found by `/challenge-pr` on #277, finding 1): Blocked 113 recommended
  closing over a sink-excluded unit on an estimate "not computed": about 1/10 of a mid-depth cell's
  rows left, about 25 a head, under the 50-row entry, so "mostly not read". The estimate set the
  median head against the entry, but a cell is read once 2 heads enter, and the session's own sink
  table implied about 1/5 left. Scaled evenly in the records, 85 of 89 cells still read at 1/5
  and 37 at 1/10. It also missed the repo's unfenced long prompts. The user decided on that
  recommendation, and the close-out repeated the estimate in four files. Rule: an estimate that
  decides between a Blocked item's options is computed from the records when it is a read of
  them, under the rule's own read condition, before the option is recommended.
- 2026-10-25, B7′ unit 0 (found by `/challenge-pr` on #278, finding 1, before the freeze): the design
  placed its sink threshold (¼ of a layer's condensed rows over 16 heads) "in the gap" of B7's sink
  table, 0.50–0.94 against ≤ 0.06. That table pooled only the heads entering each cell
  (`b7_diag.py prompts`), so it was a different count from the rule's; at 2000 one prompt's key was
  the modal partner of 63 of 224 heads, so on a layer count its sink could sit under ¼. The rule
  now counts per head, ¼ is placed against the null, and the arms plant head-sparse and
  sub-threshold sinks. Rule: a threshold said to sit in a seen gap names the producer of that gap
  and shows it computes the rule's own statistic; otherwise it is placed against a null and
  labelled so.
- 2026-10-30, T2's Blocked 120 (b) design (found by `/challenge-pr` on #287, finding 1, before the
  freeze): D5 chose e1r because it "never re-normalises the small residual" e1c does. The same
  commit added sympy checks L1–L3 for the claims around it, but not for that one. One line (equal
  token norms) shows e1r = e1c exactly (L4), so the count's main reason was false. The
  recommendation went from freezing to closing T2, which the user took (Blocked 121 (i)). The
  design and its review cost a session (7.0M context) for a unit that was then not run. Rule: when a
  design's choice rests on a closed-form claim that one statistic differs from another, the
  sympy check covers the claim the choice rests on, starting with the case where the two coincide.
- 2026-10-30, T5's proposal (found by `/challenge-pr` on #289, finding 1, before T5 opened): H1
  was argued from one contrast, Pythia-410m's output-projection SD against Dodecahedron's (7.7×),
  and 410m is the Pythia where that init is smallest. By H1's own mechanism `pythia-70m` (r 7.5) is
  as marked as Dodecahedron-32m (7.7), and the counts passed on 70m. Rule: a hypothesis built
  on a contrast is checked against every model on the side that passed, not only the one at hand.
- 2026-10-30, T5 U2 (found by its own reading): T2 read Dodecahedron's cloud at steps 1 and 9536
  and wrote "the cloud at mean cosine 0.9" as its state; T2 closed with that as a candidate cause,
  and T5's proposal, U1 and U1b set out to explain a concentration. On all 53 steps the cloud falls
  to 0.10–0.11 between those two steps (lower than any Pythia minimum), and steps 1 and 9536 are its
  two peaks. The trajectory took 8 GPU-minutes; T2's close and T5's two units of init work came
  before it. The ROADMAP row did ask "whether it ever spreads in between", but scheduled it third.
  Rule: a property read at two checkpoints is written "at steps a and b", not as a state, and the
  cheap trajectory is read before a thread spends units explaining it.
- 2026-11-03, T5 U4's freeze (`/challenge-pr` on #307, finding 3): the interaction bar was written
  max(0.1, 2√2 τ), scaling τ by I's √2 noise but not the floor, and sympy checked only the ratio
  √2, not the bar's false rate. A no-interaction null read "interaction" 6–16 % against the main
  effect's 1–8 % (σ 0.03–0.05). Fixed before code: the whole bar scales, and a planted null gates
  it. Rule: a bar derived from another bar by a noise ratio scales every term, and gets a planted
  null of its own.
- 2026-11-03, T5 U4s (found writing its producer): the U4s rule, written at the freeze and not seen
  by `/challenge-pr`, counted 77 cells; enumerating its own gate gives 79 (the split's three-together
  cell and the reverse's all-six were not counted), and "built another way" for the reverse left
  open whether it meant a GPT-NeoX build (impossible for `mha`: NeoX has no grouped KV heads). Both
  settled in the design before output (`e947ded`); cost +3 %. Rule: a rule written at a freeze
  enumerates its cells in code (a test of the count) before the count is quoted as a cost.
- 2026-11-07, prompt library U0: the design sized the library from the across-prompt SD of
  ρ_mid's *level* (SE 0.03–0.09 at 7 prompts) and called that "the size of the effects T5
  labelled"; T5 U2 scored Δ, a within-prompt difference, whose SE at 7 is 0.012–0.039, and whose
  spread is set by which text (one French and one code prompt at the extremes). `/challenge-pr` on
  #320 (finding 1) recomputed it from the same records. No run spent; D3's 1024 re-argued from
  per-subset reads, D5's re-read moved beside. Rule: a sizing computes the spread of the statistic
  the downstream rule scores, not of a quantity it is built from.
- 2026-11-07, prompt library U1 (found by running the build): U0's done-when said every item is
  "512 NeoX tokens each", and its own cut rule (the document's prefix to the end character of its
  512th token) cannot give that in general: a cut inside a whitespace run re-tokenizes `Ċ` + `Ċ`
  as one `ĊĊ`, so 14 of 1024 items per split are 511 tokens alone (test: 2 at 513). Neither the
  author nor `/challenge-pr` on #320 ran the rule on one document. Kept as drawn (re-cutting after
  seeing them is a rule change); put to the user in the PR. Same unit: the first stated reason for
  turning `trim_offsets` off (an empty whitespace span) was wrong on a second test; corrected
  before commit. Rule: a done-when that a rule's output must meet is tried on a handful of real
  inputs before the design freezes.
- 2026-11-08, N1 close-out (#329, `/challenge-pr` findings 1–3): the one page copied three
  phrasings from Blocked 145's option text instead of from the records. It placed the carried
  problem "at layer 0", where U1's own checks show every random row is a token detector. It called
  L3N669 a control "at step 512", but 512 is when its German *group* forms; L3N669 reaches F1 0.9
  only at step 3000 (`docs/lit-N.md` §2). And it said the random basis "peaks at the same steps"
  from two recorded points, while 128's births (303) exceed 512's (203). The recommendation to
  close Track N leaned on the third. All three fixed before merge; no run spent. Rule: a close-out's
  findings are re-read from the status tables and the scan, not from the Blocked item's wording.
- 2026-11-08, Track N close-out (#330, `/challenge-pr` findings 1–3), the same day as the rule
  above, so a repeat. The cited context for C2 again took Blocked 146's wording, "births at 512
  and 1000", although status-N's Q2 row, two screens up, has births at every step of a five-point
  grid. So "at C2's dates" was the grid's doing. 147's recommendation of C4 took status-C's card
  line "separates them on 410m", although ROADMAP §8 has C4 training `pythia-70m`. That
  recommendation moved to S4 once C4's scope was read. Separately, an Edit that swapped only a
  Blocked item's prefix (`146. **What follows N1**`) left the old one-line item's body on the end
  of 147's line. All fixed before merge; no run spent. Rule (adds to the one above): a
  recommendation's premises are read from the row that owns them (the ROADMAP row, the status
  table), and a one-line item is replaced whole, never by its prefix.
- 2026-11-09, S4 close-out (#335, `/challenge-pr` finding 1), a third repeat. Blocked 152's
  weakest point took ROADMAP item 15's phrase "V's gate refused on C6's 70m run" as "on
  `pythia-70m`". C6's own row and status-C put the refusal on `pythia-70m-warmup01` (0.38
  against 0.4), and `PROJECT.md` §3.68 dates V on `pythia-70m` at 256. The recommendation (C4)
  stood, and its weak point narrowed to the longer-ramp arm. Fixed before merge; no run spent.
  The rule above already covered it, so it held only where it was looked up: before writing a
  recommendation's weakest point, open the owning row of each premise, not only of its headline.
- 2026-11-14, C4 U3 (found at the close-out): U3 wrote "U3's exit is met" from its unit row
  ("R1–R3 read"), and `/challenge-pr` on #348 reviewed what was there. `design-C4.md` "Readings
  and outcomes" also names two things beside R1–R3: the loss curves and the per-head induction
  score at each checkpoint, "so 'formed' has a second witness". The witness was never run on F
  and stopped at 1000 on A0. Run at the close-out (two minutes), it dates induction at 320 on F
  against the centred date's 48, which changes how the label is read. Cost: none in compute; a
  reading closed and reviewed without it. Rule: **before a unit says its exit is met, list every
  "beside" the design's readings section names and give each a file or a line saying why not**.
- 2026-11-16 (training symmetry §9, `/challenge-pr` on #355): two headline sentences said more
  than their readings. "Late weights are held by what decay removes" compared two numbers that
  the unit's own identity (D9) forces together on any window of several decay lengths; and "the
  two batches Pythia saw first" was never set against other batches (any two give 99 %; the
  planted null, permuted token ids, had not been run). Both were one cheap control away. Rule:
  **a reading that agrees gets its null and its forced-agreement check before it gets a sentence**
  (the calibration gate, applied to description too). Also: the unit's exit condition was written
  with the results, not before.
- 2026-11-23, C4′ (e) U1 (#367, CodeRabbit), a repeat of the 2026-11-14 rule. `design-C4peg.md`'s
  E1 table names "r per prompt" beside, and `c4peg_read.py` discarded each prompt's m before
  computing it, so the records could not supply it; neither the author nor `/challenge-pr` saw the
  gap. Cost: the 30-minute GPU pass re-run (every other value reproduced exactly). Rule, sharpened:
  **the code's record schema is checked against the design's "beside" rows before the first
  output**, not only before the exit is claimed.
- 2026-11-23, C4′ (e)+(g) close-out (#370, `/challenge-pr` finding 1), a repeat of the 2026-11-16
  rule. "The schedules' final readouts agree" (r 0.977) had its forced-agreement check (the
  unigram ranks partialled out) but no null: two models of another init agree at 0.968–0.972, so
  the read sits at its ceiling and says nothing about schedules. The headline went into a PR
  title, §3.87 and STATE before review. Rule unchanged; it was skipped because the reference
  pair (another init) needed a forward pass the arms' records did not hold. That cost is minutes.
- 2026-11-25, C4′ (d)+(f) U3c (#378, `/challenge-pr` findings 1, 4). A falsified entry's score
  ("F⅒ has a transient by rule T") became a mechanism in the prose ("no threshold lies between a
  tenth and a half"), and an unscored beside label became "F½'s onset is on a step clock". Both
  reached the card, STATE's line 3 and the Now row before review. The run was cut off at 1000
  and its size was a sixth of F½'s, which leaves a weaker effect or a slower clock open. Rule:
  **a falsifier met says what the registered statement got wrong, not which alternative is
  true; the prose names the alternatives the score leaves open.**
- 2026-11-25, C4′ (d)+(f) close-out (#379, `/challenge-pr` finding 0), the same session. U3b's
  summary ("every arm with the transient has had un-adapted moments meet a high rate") went into
  the close-out's headline, PROJECT §3.88's title and STATE. Two hours earlier this session had
  read F⅒, which breaks it twice: at update 784 Adam's moments (β 0.9, 0.95) have long adapted,
  and 1e-4 is below B_O's rate, which showed none. B_O's "none" was also read past its 256
  updates. Rule: **a close-out re-derives each earlier unit's summary sentence against the last
  arm read before copying it, and a negative is quoted with its horizon.**
- 2026-11-25, C9 U1 (#381, `/challenge-pr` finding 1). GPT-2 small's at-break M (0.76–0.87) was
  written up as breaking the abstract's "every drop the count counts is a fall of the mean's
  norm", and a Parked item pointed U4 at narrowing it. The record held that sentence's own
  statistic (`m_fall_at_drops`, 1.0 on every model); M is §4's stronger "more than half the drop".
  The reader had paraphrased the sentence from memory. Rule: **a result said to break a paper
  sentence quotes the sentence from `paper/` and names the record field that tests it.**
- 2026-11-30, C8 U3 (#392, CodeRabbit). CodeRabbit found three holes in the harness: `r_iv`
  returns "holds" on an empty gate, the records cache skips files without checking the trial,
  and an orphaned checkpoint blocks a resume. It found them only after the read. By then the
  code's hashes were in P-SCH10, so they could be disclosed but not fixed. The reading fell into
  none of them. CodeRabbit first saw the code at the PR, which opened after the read: the freeze
  commit (`6e28cb1`) had no PR. Rule: **a harness whose hash will be registered gets a review
  (a draft PR with `@coderabbitai review`, or `/code-review`) at its freeze commit, before the
  registration.**
- 2026-11-30, C8′ U0 (#394, `/challenge-pr` findings 1, 2). That rule was followed this time: the
  PR opened at the freeze, and the review ran while BKL trained. It found two defects before any
  output. `hcheck` stored the resolved arm directory and `records` the symlinked one, so
  `read-late` would have refused every record. And BKL's grid saw the moved overshoot only at
  +0, +16, +32, so a transient as short as B_K↑'s could have been missed. The 57 minutes of the
  first BKL run were spent, and the run was stopped unread. The registered hashes were kept by
  wrapping `c8p` (`c8p_fine.py`), not editing it. Rules: **a control that moves an event in time
  moves its save grid with it**, and **a path compared for identity is normalised on both sides**.
- 2026-11-30, C8′ U1 (#395, `/challenge-pr` finding 1). The write-up said "neither the overshoot's
  size nor the total drift decides it; its position does". But the late arm's increment (0.155)
  lay between the two read right after the branch (0.116, none; 0.170, one), so size was not
  separated. The "too small" cut placed for that purpose sat on the manipulation check's own bar,
  so it could not fire. Rule: **a control that changes one factor names the other factor it
  moved too, and a cut meant to guard against it is placed apart from the manipulation check's
  bar**.
- 2026-11-30, C8′ (h) U0 (#397, `/challenge-pr` finding 1). The size-matched arm was to match BKL's
  "increment 0.155", which is BKL's step over its *own* ‖θ_288‖. Placement measures over A0's
  ‖θ_256‖, which is 3.7 % smaller, so the matched step would have been 3.6 % short of BKL's and the
  reading would have tilted toward "size". U1's beside ratio 0.916 (BKL's step over B_K↑'s) mixed the
  same two bases; in absolute terms it is 0.950. The review caught it before any trial. A first BKD
  run had already started (checkpoints only, nothing read) and was stopped to take finding 3.
  Rule: **a relative quantity carried from one arm to another names its base, and a match is made
  on one base**.
- 2026-11-30, C8′ (h) U1 (#398, `/challenge-pr` findings 1 and 4). The write-up gave R_size's
  label with no margin, but it held by one prompt at one state (4 of 7 at 304). Its B_K↑
  comparison column was copied from status-C's prose, not from `reading_fw128.json`, and so
  dropped B_K↑'s one-state run at 352, which made BKD look different from B_K↑ when the two are equal.
  A draft caveat also had the sign of B_K's step difference backwards. It was caught on
  recomputing, before the commit. Rule: **a label read by a count states how many votes it
  cleared by, and a comparison column is filled from the comparison's record, not its summary**.
- 2026-11-30, C8′ (j) U0 (#400, `/challenge-pr` findings 1 and 3). The finer grid's reading was
  justified by "added states can only split a run". They can also lengthen a run past `SPAN_MIN`
  or hold a later one, and the rule read only whether *a* transient was present, so a run 290–312
  would have confirmed a run 280–304 that broke at 289. The planted test checked only the split the
  author had in mind. The matched scale was also one of two defensible ones, and the band excluded
  the other. Both were caught before any output. Rule: **a rule that reads the same arm on two grids
  compares the runs, not their presence, and its tests plant each way the denser grid can change
  the answer**.
- 2026-11-30, C8′ (j) U1 (#401, `/challenge-pr` findings 1–3). The fix above compared runs only
  when B_K↑'s grid had one; on the "F only" branch `compare` still read presence, so a finer-grid
  run 80–96 updates after the overshoot would also have read "timing". The design's gloss on that
  branch ("timing holds there") also missed that B_K↑'s grid, not the finer one, is the grid matched
  by offset to BKL's, so "F only" could never mean timing. The write-up's "one prompt fewer leaves
  no run" was checked against the first run, not against the later run that would take its place.
  Found after output; the label stands and the gloss is withdrawn. Rule: **a fix for one branch of
  a comparison is applied to every branch, and a design states which grid is the matched one
  before saying what a grid-only reading means**.
- 2026-11-30, C8′ (k) U1 (#404, `/challenge-pr` findings 1–3). The rule reads every gated τ, but the
  write-up's asides were checked at τ ≤ 1e-4 only: "the rejected one-sided null gives 1/32" (1/16 at
  3e-4, so it would not have separated either), "the ties are the same two prompts in both pairs"
  (BKX − BKL has three), and "(l) moves it if camus or latex comes apart" (3e-4 needs camus and
  hdbscan both). The label was right; three sentences beside it were not. Rule: **a sentence about
  the read, counterfactual or not, is checked at every cell the rule reads, the binding one first**.
- 2026-11-30, C8′ (k) (CodeRabbit on #404). The fix for #403's finding 1 split one R_k row on
  BKM − BKX "A higher" or not. "Not" includes "B higher", where the new label ("BKX separated from
  neither") is false. Not on U1's path; disclosed, not edited (hashed). The tests planted "A higher"
  and "not separated" for the third pair, never "B higher". Rule: **a row split on a new pair is
  tested on every label that pair can take**.
- 2026-12-01, C8′ (m) U1 (CodeRabbit on #408). Blocked 193's recommended option said the rule edit
  costs "U1's `calibrate` re-run (CPU, seconds)". `c8pm.code_sha` hashes the rules file too, and
  `calibrate` refuses records made under another `code_sha`, so the edit means re-making U1's
  records (≈ 25 GPU-min). Neither the author nor `/challenge-pr` opened `code_sha`; two code
  findings that would re-hash it made the next session read it. Rule: **an option that edits hashed
  code prices it by reading what checks that hash, not by what the edit touches**.
- 2026-12-01, C8′ (m) U1b (`/challenge-pr` on #409, findings 1–3). The first registration gate
  hashed only `c8pm.py` and `c8pm_rules.py`, while S is counted by `c8pk_rules`, `c4pdf_rules`
  and `core.metrics`, records come from `c2_dose`, and the τ's from a data file (P-SCH11's entry
  already named the file it called). A test asserted that the real registry refuses, so the user's
  own registry commit would have turned CI red. The draft labelled the combined `code_sha` "c8pm.py",
  so hashing the named file would not match. Each cost one more 24-min re-make. Rule: **a
  registered instrument names every file on the path from input to label, each hash labelled with
  what it covers, and no test reads the live registry**.
- 2026-12-02, C8′ (n1) (#426). The reply to `/challenge-pr` said "I also replaced 'at least partly
  that floor' with the multiplicative account" and "none is open from my side"; the sentence
  stayed (the new paragraph was added below it), and CodeRabbit's ten findings on the same PR
  had no reply. CodeRabbit flagged the sentence; the close-out fixed it and answered the ten.
  Rule: **a reply that says "replaced X" greps the pushed tree for X first, and "none open"
  counts every reviewer's threads, not only the one being answered.**
- 2026-12-04 (the tie-share refusal, Blocked 212 (8)). §3.99 (#439) said the pairing arm's
  calibration rates were "identical" after its fix, but `claims/calibration/changepoint_colocation.json`
  had not been rewritten since `73f566c`. Re-running it with `--write` for this unit moved the
  8-unit reciprocal column (0.0433 → 0.0367) and `mean_p`, and disabling the new refusal gave the
  same numbers back, so #439 was the cause. The comparison had read the printed `reject=` column
  only. Rule: **"the record is unchanged" means the producer re-wrote it and `git diff` on the
  record is empty, not that one printed column matched by eye.**
- 2026-12-04, B7′ unit 1b (#454, `/challenge-pr` finding 1). The reserve planted "a sink in every
  prompt" (mid layers, every head) on B7's 2000 picture, and the write-up said real data was
  "nearer G10's plant" and the plant held "for 6 of 7 prompts". B7's own status says the five prose
  prompts leave their key from 8000, and the gate's G8 shows none of them holds a key in 7–20 at
  143000. check5 showed the five *persist*; I read that as "they carry a sink". Rule: **a plant
  claimed to model the data is checked against the data at the steps it will be read on (here the
  sink set per prompt and layer band at 512, 8000, 143000), not against the step that motivated it.**

- 2026-12-05, B7′ (c)'s close-out and (c′) unit 1 (#460 finding 1, #462 finding 1): twice in a
  day, a write-up read a result from a label instead of the numbers. First, "induction partners
  persist from 1000" was dated to B3's light cone, but 1000 is the first step the read can
  see. Second, "self persists query by query, prev is profiles meeting" came from prev's cells
  crossing the C ≥ 0.5 "not separable" rule. Prev's own excess was unchanged across that
  step, and its normalised excess was above self's. Rule: **a contrast between two cells or
  classes is stated from their numbers side by side (the excess and its room), never from
  which side of a rule's threshold each fell; a first readable step is not an onset**.
- 2026-12-07 (C8′ (r″), `/challenge-pr` on #471, round 3): the close-out headlined "both state and
  step contribute" from a beside row the unit's own 2× rule would have read "neither", and two of
  its ratios divided by one cell (0.040) that a post hoc control later put below a re-run noise
  step's cost (0.078). The same session had already narrowed two other conclusions after rounds 1
  and 2. Rule: **a headline comes from the rule's cells; a ratio's denominator is compared with a
  noise step of the same kind before the ratio is quoted**.

- 2026-12-07, `/challenge-pr` on #473, round 2: the answer on the PR replied to "your three questions"
  from the skill's one-paragraph summary, without reading the comment's own questions, and answered
  three other ones; a correction followed. Rule: **open the review comment itself and quote each
  finding and question before answering it on the PR.**
- 2026-12-10, `/challenge-pr` on #478: the same again. The first answer on the PR was written from
  the forked skill's summary; the comment itself also had 4 (iv) (a KeyError, not a refusal, on an
  older arm), a "Not established" wording for finding 3, and four direct questions. They were found
  only while writing this lesson's neighbour, and answered in a second comment. The rule existed and was
  not applied, because the skill's summary reads like the comment. **Fetch the comment body
  (`gh api …/issues/comments/<id>`) before the first word of the answer.**
- 2026-12-10, C10 U1 known answer 3: it compared to a two-digit value in the ROADMAP ("0.39"), itself
  a double rounding of `PROJECT.md`'s 0.385 (0.3846), and refused a correct producer at 0.0005. Quote
  a known answer from the record or the most precise copy, never from a summary that rounded it.
- 2026-12-10, `/challenge-pr` on #479 (C10 U2): "mostly the same heads turn back" was read from
  P(up | dipped) ≈ 0.6 without its base rate. P(up) was the same, and P(up | not dipped) was higher on
  30 of 31 runs. A one-sided bar ("above ½") was also read as its complement ("a lasting state" on 410m),
  though 8 of 10 seeds were only "not separated". The design had said no null was claimed, and the
  write-up claimed one anyway. A third problem: a known answer planted on every head alike (zero variance)
  could not measure the rule's noise; an order-only pair could. Rules: **a conditional share is quoted
  beside its complement; a one-sided test reports three ways; a separation rule is run on a same-kind
  noise pair before its separations are read.**
- 2026-12-13, CodeRabbit on #482 (C8′ (s3f)): the rebuild gate named an Adam state's tensors with
  `named_parameters()`'s order, but the optimiser indexes its state by its own parameter groups (`make_opt`
  puts the 2-D weights first: 75 of 76 positions differ), so the gate's per-group medians and cosines sat on
  the wrong groups, and "attention" matched `post_attention_layernorm.weight`. Σ√v was untouched, the
  corrected medians (MLP 1.017, attention 1.026) are inside the bands, and the gate's verdict stands; neither
  my read of the code, the planted-values tests nor `/challenge-pr` (which checked the gate's numbers, not
  its labels) saw it. The tests planted a state *and* the names from the same list. Rule: **an index into an
  optimiser's state maps to names through `opt.param_groups`, never `named_parameters()`; a test of a
  grouped statistic plants a state whose groups differ.**

- 2026-12-13, my answer to `/challenge-pr` round 7 on #482: I wrote "tier 1 and tier 3 had finished on the previous head" without
  looking; `gh run list` showed those runs cancelled by the next push (a push cancels the run in flight; of the last seven heads,
  four had their runs cancelled by the next push, within minutes of it). I posted a correction and stopped pushing until the run on the current head finished.
  **Before a sentence says what CI did, read `gh run list` for that sha; and a push inside ten minutes of the last cancels its checks.**
- 2026-12-16, `/challenge-pr` round 2 on #485 (C8′ (s3p)). I headlined the result "neither group carries the pairing
  alone" in STATE, EXTENDED_STATE and status-C. Two things were wrong with it:
  - The design's own table uses "neither" for the opposite outcome, in which both swaps *keep* the excess.
  - "Needs 256's m in both groups" claimed a location that the same section's "not established" said the unit could not separate from fragility.

  I wrote the headline from the reading I favoured, not from what the two numbers allow.
  **A headline uses the frozen table's words only for the outcome they name. Before it goes into STATE, check it against the section's own "not established".**

- 2026-12-18, `/challenge-pr` on #488: **I read a cross term as a distance.** X20e's beside statistic m (A's part of
  d⟨x̂_i, x̂_k⟩ on same-id pairs) was positive, and I wrote "A pulls identical tokens together" into the page, the card,
  STATE and EXTENDED_STATE. A pair's distance also moves with each token's own term (same order here); the distance rate
  (one function, 1 GPU-min) reads the opposite: A moves them apart from 512. Same review: "comparable" had no reference
  (step 0 reads 0.59), and X20f's "lands in keys/queries" held for every head of the layer. Twice in the session I also
  wrote a time I had not read from the clock (a freeze "06:05" that was 05:50; "07:00" at 06:08). Rules: **a sign claim
  about pairs is read on the pair's distance (or the quantity C5 measures), not on one term of its rate; a size gets a
  reference (step 0, peers) before it gets an adjective; a timestamp in a doc comes from `date`.**
- 2026-12-18 09:47 (`x21_vnull_extra.py`): **a guessed timestamp again**, "fixed before output (12-18 10:05)" written at
  09:47, into a hashed docstring, hours after the rule "timestamps from `date`" landed. Kept (editing it stales the
  record's hash); the page states the real time. Rule: **run `date` in the same call that writes a time.**
- 2026-12-23 (`/challenge-pr` on #494): C8′ (d)'s post hoc note dated one τ arm's later run onto all of them and named
  one of the first window's two transitions, written from a printout sampled at a few states. Rule: a sentence about
  "the run" or "the transition" is computed over every state and every arm before it is written.
- 2026-12-27 (`/challenge-pr` on #495): "≈ 700 × larger than the control" was the two MLPs' growth within one run
  (updates 256 to 264); against the control it is 170–480 ×. Written into the PR, STATE, two status files and the queue
  before anyone divided the right two numbers. Rule: **a ratio is computed from the record, with both sides named, before
  it is copied anywhere.**
- 2026-12-27 (audit of #495's pages against their records): seven figures were wrong in the last digit or in scope.
  7.93 for 7.9248, 0.029 for 0.02845, "≤ 0.12" for 0.124, 0.45 % for 0.456 %, previous-token 0.36 for 0.355, copy
  gain 0.03 for 0.0248, and a variance ratio quoted over states with no control. Most were typed from a printout
  already rounded to three places and rounded again. No reading moved. Rule: **round once, from the record.** This is
  past the third instance and has no code yet: a doc-against-records number match passes most wrong digits (the paper's
  check catches 42 %).


## 12. Deleted, then needed

**What happens.** Something is deleted (a branch, a file, a run directory) and
a later session needs it. The code is usually the cheap part to lose, since
tooling has moved on and a revival would rewrite it anyway. The expensive part
is the *intent*: why it was built, what it was meant to test, and what building
it taught. When the only copy of that is inside the deleted thing, it goes too.

**Log every instance here**, newest first: what was deleted, when, what needed
it, and what was recovered.

**Instances.**
- 2026-12-04, found not needed: B-pre's inputs, the 410m OV projectors
  (`data/phase12/p2_eigenspectra_*/ov_projectors_pythia-410m-step{0,1000,143000}.npz`),
  are on no drive under that path (directories last modified 2026-11-01 14:22, the
  2026-11-01 cleanup; an older 2026-08-13 run sits in `HDD_1TB/Mets_archive`). The
  record and `status-7.md` still named them, and `b_pre_check.py`'s re-run line now
  fails. P-ST1's readability check needed only their traces (per step and layer),
  which B-pre's record carries. A real `P-ST1` run would recompute them from the
  weights (CPU). Noted under `status-7.md` "B-pre" ("How to re-run").
- 2026-09-25, the same Phase 1d, **code needed after all**: the user put
  Phase 10 on hold to settle what a cluster is. The tag still held all 5 069
  lines, so restoring took three small drift fixes and the gate stayed intact.
  A rewrite would have cost days. The first real layer then crashed
  (`separation_score` on a null draw with one cluster per token), a case no
  synthetic fixture produced (lesson 2's rule: run on real output first).
  Keep `dead/*` tags until the phase is either revived or formally dropped
  (`p1d_cluster_ensemble/status-1d.md` "Revived 2026-09-25").
- 2026-09-23 → needed 2026-09-24: the "delete every branch except `main`"
  cleanup took `claude/particle-methods-comparison-vpuads` (Phase 1d, 5 069
  lines) and `claude/visualize-mets-results-sl2ya5` (one 255-line tool), both
  listed in `INDEX.md` as "do not delete". The check ran on the 3 non-ancestor
  branches, not on that list. Needed next day: 1d is the obvious tool for Phase
  10's "HDBSCAN partition not reproducible" (`status-10.md` §3). Recovered from
  two unpushed local `dead/*` tags: 1d's design, status, findings and the text
  of its never-registered `P-C1`–`P-C4` now sit in `archive/p1d_cluster_ensemble/`,
  and the viz tool's purpose sits in `INDEX.md`. The code was let go (user,
  2026-09-24).
- 2026-09-24, found not needed yet: Phase 3's headline run (decoder→V
  0.484 / 0.501) is on no drive; only an earlier partial run survives
  (`archive/p3_crosscoder/status-3.md` "Runs on disk"). The intent survived in
  `status-3.md` and `design-3.md`; the evidence did not (lesson 1).

**The rule now.** Code may be deleted; intent may not. Before deleting
anything with work in it that exists nowhere else, move its design/status docs
(why it exists, what it tests, what it found, any predictions written) to
`main`, under `archive/` if frozen, with a `FROZEN.md` saying where the code
went and when to rebuild. A list that says "do not delete" is checked by the
cleanup itself, not by memory. Status: ⚠️ prose only; a cleanup is rare enough
that a lint is not proposed.
