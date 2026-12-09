"""C8′ (s1′f)'s pinned U1 S readings (`design-C8ps1f.md`), one per arm, each set after that arm's U1 S
(and its size gate) and before any of its hybrids. Kept out of `c8ps1f.code_sha()` so that pinning
leaves the hash the hybrids carry unchanged."""
S_SHA = {
    "BKd158h_R": "ccaa4e7b727a",   # 2026-12-09: S 2.41, gate missed ("not size-matched"); never patched
    "BKd158q_R": "ca3ac03d7b20",   # 2026-12-09: S 0.18, gate missed ("not size-matched"); never patched
    "BKd158w5_R": None,
    "BKd158w6_R": None,
    "BKd158w7_R": None,
}
