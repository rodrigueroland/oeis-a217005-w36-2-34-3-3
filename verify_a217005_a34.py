#!/usr/bin/env python3
"""
Independent zero-dependency verifier for the maximal valid coloring proving
OEIS A217005: a(34) = W(36; 2^34, 3, 3) >= 77.

Author: Rodrigue ROLAND (ORCID 0009-0007-1319-7083)
Date:   2026-12-20
"""

from __future__ import annotations
import sys

J_JOKERS = 34
N_WITNESS = 76
WITNESS = "2211221010020220011220101100012200010100000022000021221000110102202201102011"


def verify_coloring(cert: str, j_jokers: int) -> tuple[bool, str]:
    n = len(cert)
    if n == 0:
        return False, "Empty coloring"
    for idx, ch in enumerate(cert):
        if ch not in ("0", "1", "2"):
            return False, f"Invalid symbol {ch!r} at 1-based position {idx + 1}"
    zeros = sum(1 for ch in cert if ch == "0")
    if zeros > j_jokers:
        return False, f"Too many singleton-color positions: {zeros} > {j_jokers}"
    for a in range(n):
        ca = cert[a]
        if ca == "0":
            continue
        for d in range(1, (n - 1 - a) // 2 + 1):
            if cert[a + d] == ca and cert[a + 2 * d] == ca:
                return False, f"Monochromatic 3-AP ({a + 1}, {a + 1 + d}, {a + 1 + 2 * d}) in color {ca}"
    return True, f"VALID: N={n}, singleton_colors={zeros}/{j_jokers}, monochromatic_3APs=0"


def main() -> int:
    assert len(WITNESS) == N_WITNESS, f"Expected length {N_WITNESS}, got {len(WITNESS)}"
    ok, msg = verify_coloring(WITNESS, J_JOKERS)
    print(f"OEIS A217005 a(34) = W(36; 2^34, 3, 3) >= {N_WITNESS + 1}")
    print(f"Witness (len={N_WITNESS}): {WITNESS}")
    print(f"Status : {msg}")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
