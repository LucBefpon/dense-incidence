"""Finite checks for the manuscript. Run with python3 -I -B checks/check_manuscript.py.

These tests cover arithmetic and routing. They neither implement the analytic
oracles nor estimate thresholds for the asymptotic results.
"""

from collections import Counter
from fractions import Fraction as F
from itertools import combinations, permutations, product
from math import ceil, floor


def tables():
    rows = [x for x in product((0, 1), repeat=4) if sum(x) == 2]
    valid = [t for t in product(rows, repeat=4)
             if all(sum(col) == 2 for col in zip(*t))]
    assert len(valid) == 90
    for row in rows:
        counts = Counter(t[1] for t in valid if t[0] == row)
        assert sorted(counts.values()) == [1, 2, 2, 2, 2, 6]
        assert counts[row] == 1
        assert counts[tuple(1 - a for a in row)] == 6
    print("4 by 4 tables: 90 solutions, all six second-row profiles verified")


def endpoints():
    sizes = set(range(161))
    sizes.update(2**j + i for j in (8, 16, 32, 128) for i in (-1, 0, 1))
    tolerances = {F(p, q) for q in range(3, 31) for p in range(1, (q + 1)//2)}
    tolerances.update((F(1, 102**4), F(2**1000, 3*2**1000+1)))
    trials = 0
    for z, eps, sign in product(sorted(sizes), sorted(tolerances), (-1, 0, 1)):
        estimate = z * (1 + sign * eps/64)
        lo, hi = ceil((1-eps/4)*estimate), floor((1+eps/4)*estimate)
        assert (1-eps)*z <= lo <= ceil((1-eps/8)*z) <= z
        assert z <= floor((1+eps/8)*z) <= hi <= (1+eps)*z
        if z:
            assert lo.bit_length() >= z.bit_length()-1
            assert (hi-1).bit_length() <= (z-1).bit_length()+1
            width = ceil(2*z*(1+sign*F(1, 10)))
            assert 3*z <= 2*width and width <= 4*z
        trials += 1
    print("Root rounding and restart widths:", trials, "rational cases")


def order_guard():
    # Every 2-regular graph on 7 vertices is a 7-cycle or a 3- and a 4-cycle.
    # The product mean on K7 is 1/3. Use a deliberately tight test at small
    # sizes to exercise both passing and failing paths. Use exact lists inside
    # each block so that recognition tests only the guard and order selection.
    def cycle(seq):
        return frozenset(tuple(sorted(e)) for e in zip(seq, seq[1:]+seq[:1]))

    vertices = tuple(range(7))
    graphs = {g for p in permutations(vertices)
              for g in (cycle(p), cycle(p[:3]) | cycle(p[3:]))}
    assert len(graphs) == 465
    orders = list(permutations(vertices, 3))
    pairs = list(combinations(vertices, 2))
    objects = sorted(tuple(int(e in g) for e in pairs) for g in graphs)
    width = 2*len(objects)
    canonical = {}
    passed = rejected = 0
    valid_descriptions = []
    for block, order in enumerate(orders):
        position = {v: j for j, v in enumerate(order)}
        edge_order = sorted(range(len(pairs)),
                            key=lambda k: min(position.get(v, 3) for v in pairs[k]))
        ordered = sorted(objects, key=lambda x: tuple(x[k] for k in edge_order))
        for rank, x in enumerate(ordered):
            remaining = set(vertices)
            residual = [2]*len(vertices)
            accepted = True
            for v in order:
                remaining.remove(v)
                for j in remaining:
                    residual[j] -= x[pairs.index(tuple(sorted((v, j))))]
                # Only exposed edges are used for the prefix test.
                guard = all(abs(3*residual[i] - (len(remaining)-1)) <= 2
                            for i in remaining)
                # Direct test on the full object for comparison.
                inside = Counter(i for k, e in enumerate(pairs)
                                 if x[k] and set(e) <= remaining for i in e)
                assert all(residual[i] == inside[i] for i in remaining)
                assert guard == all(abs(3*inside[i] - (len(remaining)-1)) <= 2
                                    for i in remaining)
                if not guard:
                    accepted = False
                    break
            if accepted:
                code = block*width + rank
                canonical.setdefault(x, code)
                valid_descriptions.append((code, x))
                passed += 1
            else:
                rejected += 1
    assert set(canonical) == set(objects)
    assert passed > len(objects) and rejected > 0
    image = {i: x for i, x in valid_descriptions if canonical[x] == i}
    assert len(image) == len(objects)
    assert all(image[canonical[x]] == x for x in objects)
    assert all(0 <= i < len(orders)*width for i in image)
    assert passed + rejected == len(objects)*len(orders)
    print("Suffix test:", len(objects), "objects,", len(orders), "orders,",
          rejected, "rejected paths,", passed-len(image), "duplicate descriptions excluded")


def range_draw():
    for m in range(1, 258):
        live = [] if m == 1 else [0]
        counts = [int(m == 1)] * m
        for k in range(25):
            assert live == list(range(2**k % m))
            assert counts == [2**k // m] * m
            expanded = [2*c+bit for c in live for bit in (0, 1)]
            counts = [2*c for c in counts]
            if len(expanded) >= m:
                for result in expanded[:m]:
                    counts[result] += 1
                live = [c-m for c in expanded[m:]]
            else:
                live = expanded
    print("Uniform range: exact survivor and output counts through depth 24 for sizes 1..257")


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Run these checks with assertions enabled.")
    tables()
    endpoints()
    order_guard()
    range_draw()
