# Fast Sudoku solver for the make.fun 64-Grid Sudoku Sprint.
#
# main.py at the root of the repository, run by Python 3.13.
# Reads the single case in /input/<id>.in (first line N, then N lines of
# 81 digits) and writes /output/<id>.out (N lines of 81 solved digits).
# Only the standard library is used. No network, no files besides the
# case input and the answer output.
#
# Method: SWAR (SIMD within a register). The whole board is one 1296-bit
# integer: 81 lanes of 16 bits, lane i holding cell i's 9-bit candidate
# mask plus a guard bit that stops borrows from crossing lanes. Naked
# singles, zero-lane (contradiction) checks and per-lane popcounts are
# all computed for the full board at once with a handful of big-int
# operations, which CPython executes in C. Search is depth-first over
# the cell with the fewest candidates.

import os
import sys

# ---- packed-board constants (computed once at import) ----
# ONES has bit 0 set in every 16-bit lane; GUARD has bit 15 set.
ONES = ((1 << 1296) - 1) // 0xFFFF
GUARD = ONES << 15
FULL = ONES * 0x1FF  # candidate bits 0..8 set in every lane
_MASK5555 = ONES * 0x5555
_MASK3333 = ONES * 0x3333
_MASK0F0F = ONES * 0x0F0F
_MASK00FF = ONES * 0x00FF

# The 27 units (9 rows, 9 columns, 9 boxes) as tuples of cell indices.
_UNITS = tuple(
    tuple(r * 9 + k for k in range(9)) for r in range(9)
) + tuple(
    tuple(k * 9 + c for k in range(9)) for c in range(9)
) + tuple(
    tuple((br * 3 + r) * 9 + bc * 3 + c for r in range(3) for c in range(3))
    for br in range(3) for bc in range(3)
)
# _UNIT_BIT0[u]: bit 16*i set for every cell i of unit u.
_UNIT_BIT0 = tuple(
    sum(1 << (16 * i) for i in u) for u in _UNITS
)


def _hidden_singles(M, singles):
    """Find all hidden singles in one scan: digits that appear in
    exactly one cell of a unit, where that cell is not already single.
    Returns a list of (cell, digit). M is the per-lane candidate masks
    (B - GUARD); `singles` marks the already-single lanes."""
    out = []
    seen = set()
    for d in range(9):
        cells = (M >> d) & ONES
        if not cells:
            continue
        for u in _UNIT_BIT0:
            c = cells & u
            if c and (c & (c - 1)) == 0:
                i = (c.bit_length() - 1) >> 4
                if (singles >> (16 * i)) & 1 or i in seen:
                    continue
                seen.add(i)
                out.append((i, d))
    return out
_ROW = [0] * 9
_COL = [0] * 9
_BOX = [0] * 9
for _i in range(81):
    _b = 1 << (16 * _i)
    _r, _c = divmod(_i, 9)
    _ROW[_r] |= _b
    _COL[_c] |= _b
    _BOX[(_r // 3) * 3 + _c // 3] |= _b
PEER_ONES = tuple(
    (_ROW[i // 9] | _COL[i % 9] | _BOX[(i // 27) * 3 + (i % 9) // 3])
    & ~(1 << (16 * i))
    for i in range(81)
)
LANE = tuple(0xFFFF << (16 * i) for i in range(81))


def _propagate(B):
    """Apply naked singles until fixpoint.

    Returns (B, solved) with B the propagated board, or (None, False)
    on contradiction. `solved` is True when every cell holds one digit.
    """
    done = 0
    while True:
        M = B - GUARD  # per-lane candidate masks; borrow-safe (guard bit)
        # Zero-lane check: fold each lane's 9 bits onto its bit 0
        # (sequential folds; bit 8 handled separately to avoid pulling
        # the next lane's bits in).
        Z = M | (M >> 1)
        Z |= Z >> 2
        Z |= Z >> 4
        Z = (Z | (M >> 8)) & ONES
        if Z != ONES:
            return None, False
        # Lanes that are single: mask & (mask - 1) == 0 per lane.
        T = M & (M - ONES)
        S = T | (T >> 1)
        S |= S >> 2
        S |= S >> 4
        S = (S | (T >> 8)) & ONES
        singles = ONES & ~S
        if singles == ONES:
            # Every cell holds one digit, but peer singles can share a
            # digit when they resolve in the same round, so verify the
            # board is a valid Sudoku before calling it solved.
            for u in _UNITS:
                m = 0
                for i in u:
                    m |= 1 << (((M >> (16 * i)) & 0x1FF).bit_length() - 1)
                if m != 0x1FF:
                    return None, False
            return B, True
        new = singles & ~done
        if not new:
            # Naked singles stalled: find hidden singles in one scan,
            # apply them all, then resume naked propagation.
            found = _hidden_singles(M, singles)
            if not found:
                return B, False
            for i, d in found:
                B = (B & ~LANE[i]) | (((1 << 15) | (1 << d)) << (16 * i))
                B &= ~(PEER_ONES[i] << d)
                done |= 1 << (16 * i)
            continue
        done |= new
        while new:
            low = new & -new
            new ^= low
            i = (low.bit_length() - 1) >> 4
            d = ((M >> (16 * i)) & 0x1FF).bit_length() - 1
            B &= ~(PEER_ONES[i] << d)


def _mrv(B):
    """Pick the unsolved cell with the fewest candidates.

    Returns (cell index, candidate mask). Assumes B is propagated.
    """
    M = B - GUARD
    # Parallel popcount, one 16-bit lane at a time (SWAR).
    x = M - ((M >> 1) & _MASK5555)
    x = (x & _MASK3333) + ((x >> 2) & _MASK3333)
    x = (x + (x >> 4)) & _MASK0F0F
    x = (x + (x >> 8)) & _MASK00FF
    for k in (2, 3, 4, 5, 6, 7, 8, 9):
        t = x ^ (k * ONES)
        Z = t | (t >> 1)
        Z |= Z >> 2
        cand = ONES & ~Z
        if cand:
            low = cand & -cand
            i = (low.bit_length() - 1) >> 4
            return i, (M >> (16 * i)) & 0x1FF
    return -1, 0


def _search(B):
    """Depth-first search on the packed board. Returns a solved board
    (packed int) or None."""
    B, solved = _propagate(B)
    if B is None:
        return None
    if solved:
        return B
    i, mask = _mrv(B)
    while mask:
        bit = mask & -mask
        mask ^= bit
        d = bit.bit_length() - 1
        B2 = (B & ~LANE[i]) | (((1 << 15) | bit) << (16 * i))
        B2 &= ~(PEER_ONES[i] << d)
        got = _search(B2)
        if got is not None:
            return got
    return None


def solve_one(grid):
    """Solve one 81-digit grid string. Returns the solved 81-digit string."""
    B = GUARD | FULL
    for i, ch in enumerate(grid):
        if ch != "0":
            d = ord(ch) - 49  # '1'..'9' -> 0..8
            B = (B & ~LANE[i]) | (((1 << 15) | (1 << d)) << (16 * i))
            B &= ~(PEER_ONES[i] << d)
    B = _search(B)
    if B is None:
        return None
    M = B - GUARD
    return "".join(chr(49 + ((M >> (16 * i)) & 0x1FF).bit_length() - 1)
                   for i in range(81))


def main(argv):
    in_dir = argv[1] if len(argv) > 1 else "/input"
    out_dir = argv[2] if len(argv) > 2 else "/output"
    names = os.listdir(in_dir)
    name = names[0]
    case_id = name[:-3] if name.endswith(".in") else name
    with open(os.path.join(in_dir, name), "r") as f:
        lines = f.read().split()
    n = int(lines[0])
    grids = lines[1:1 + n]
    out = []
    for g in grids:
        solved = solve_one(g)
        out.append(solved if solved is not None else g)
    os.makedirs(out_dir, exist_ok=True)
    with open(os.path.join(out_dir, case_id + ".out"), "w") as f:
        f.write("\n".join(out) + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
