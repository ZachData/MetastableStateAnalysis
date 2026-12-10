"""C8′ (s1′i)'s pinned S readings (`design-C8ps1i.md`), one per arm, each set after that arm's S
reading is written and before ``c8ps1i read`` takes it. Kept out of `c8ps1i.code_sha()`."""
S_SHA = {
    "BKd158w6_3": "d5043de6e581",   # 2026-12-09: S 1.03
    "BKd158w5_3": "7f27fe3b52e4",   # 2026-12-09: S 0.24
    "BKd158q_3": "b50eb9b4c43b",    # 2026-12-09: S 0.14
    "BKd158sk_3": "201a20c99542",   # 2026-12-09: S 1.03 (sum 263 over 256 items, as w6_3's; 64 % of items equal)
    "BKd158w8_3": None,             # not run (R_sw: "switch at 5→6")
    "BKd158w6b_3": "843dba468aa8",  # 2026-12-10 (Blocked 229): S 1.18, w6_3's re-run; pinned after its S, before `rerun`
}
