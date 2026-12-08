"""C8′ (s1′e)'s pinned U1 S readings (`design-C8ps1e.md`), one per arm, each set after that arm's U1 S
and before any of its hybrids. Kept out of `c8ps1e.code_sha()` so that pinning the second arm leaves
the hash the first arm's hybrids carry unchanged."""
S_SHA = {
    "BKM_R": "63f02a9a0ba9",       # 2026-12-08: S 1.062 per item; (p)'s S and (o″)'s excess reproduced
    "BKd158_R": "16f711d6f82b",    # 2026-12-08: S 5.605 per item; (p)'s S reproduced, the arm's check passed
}
