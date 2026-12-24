"""Bounded integration checks for the dense-incidence manuscript candidate.

Run with: python3 -I -B checks/test_integration.py
No network, no external packages, no RNG; exact finite arithmetic only.

Scope and limits:
- Corroborates the Appendix A inherited-label modulo-p collision counterexample
  (VERDICT.md), the local-numbering repair (1..r in original label order with
  deterministic tie-breaking), exact t-wise independence on small finite fields,
  downstream coverage and exact-uniform-sampling failure/recovery on all 465
  2-regular graphs on 7 vertices, and Appendix B / OR redundancy algebra.
- Does not implement the full asymptotic algorithms or verify asymptotic cutoffs.
"""

from collections import Counter
from fractions import Fraction as F
from itertools import combinations, permutations, product
from math import comb, isqrt, log, log2, pi


def is_prime(n: int) -> bool:
    if n < 2:
        return False
    if n % 2 == 0:
        return n == 2
    for d in range(3, isqrt(n) + 1, 2):
        if n % d == 0:
            return False
    return True


def least_prime_in_interval(lo: int, hi: int) -> int:
    for p in range(lo, hi + 1):
        if is_prime(p):
            return p
    raise AssertionError(f"No prime in [{lo}, {hi}]")


def eval_poly(coeffs, x: int, p: int) -> int:
    acc = 0
    for c in reversed(coeffs):
        acc = (acc * x + c) % p
    return acc


def order_from_seed(labels, coeffs, p: int, local_numbering: bool):
    """Return removal order (decreasing priority, tie-break by original label).

    If local_numbering=True, evaluate at 1..r in increasing original label order.
    If local_numbering=False, evaluate directly at the inherited labels mod p.
    """
    sorted_labels = sorted(labels)
    if local_numbering:
        # Local index idx in 1..r strictly preserves original label order.
        priorities = [
            (eval_poly(coeffs, idx, p), idx, lbl)
            for idx, lbl in enumerate(sorted_labels, start=1)
        ]
        # Decreasing priority; tie-break by increasing original label (== local index).
        by_orig = sorted(priorities, key=lambda item: (-item[0], item[2]))
        by_local = sorted(priorities, key=lambda item: (-item[0], item[1]))
        assert by_orig == by_local
        return tuple(item[2] for item in by_orig)
    else:
        priorities = [
            (eval_poly(coeffs, lbl % p, p), lbl)
            for lbl in sorted_labels
        ]
        ordered = sorted(priorities, key=lambda item: (-item[0], item[1]))
        return tuple(item[1] for item in ordered)


def build_cut_solution(order, d: int):
    """Build the §5.2 / VERDICT.md d-regular solution on K_{2d+1} defeating `order`.

    A0 = last d vertices of `order`, B0 = first d+1 vertices.
    Take all cross edges (A0, B0), remove a d-edge matching saturating A0,
    and pair the d matched vertices of B0 by a (d/2)-edge matching.
    """
    r = 2 * d + 1
    assert len(order) == r and d % 2 == 0 and d >= 2
    b0 = list(order[: d + 1])
    a0 = list(order[d + 1 :])
    assert len(a0) == d and len(b0) == d + 1

    # Matching saturating A0: pair a0[i] with b0[i] for 0 <= i < d.
    edges = set()
    for i, u in enumerate(a0):
        for j, v in enumerate(b0):
            if i != j:
                edges.add(tuple(sorted((u, v))))
    # Match the d affected vertices b0[0..d-1] in pairs.
    for i in range(0, d, 2):
        edges.add(tuple(sorted((b0[i], b0[i + 1]))))

    # Verify d-regularity and zero full row sums for b_{ij} = y_{ij} - 1/2.
    deg = Counter(u for e in edges for u in e)
    assert all(deg[v] == d for v in order)
    for u in order:
        row_sum = sum(
            (F(1, 2) if tuple(sorted((u, v))) in edges else F(-1, 2))
            for v in order
            if v != u
        )
        assert row_sum == 0

    # Verify suffix A0 has zero internal edges and discrepancy -(d-1)/2 per row.
    for u in a0:
        internal_deg = sum(1 for v in a0 if v != u and tuple(sorted((u, v))) in edges)
        assert internal_deg == 0
        suffix_disc = sum(
            (F(1, 2) if tuple(sorted((u, v))) in edges else F(-1, 2))
            for v in a0
            if v != u
        )
        assert suffix_disc == F(-(d - 1), 2)
    return edges


def max_suffix_discrepancy(order, edges, min_s: int):
    """Maximum |sum_{j in S, j != i} (y_{ij} - 1/2)| over all suffixes S of size >= min_s."""
    r = len(order)
    worst = F(0)
    for s in range(min_s, r + 1):
        suffix = order[r - s :]
        for u in suffix:
            disc = abs(
                sum(
                    (F(1, 2) if tuple(sorted((u, v))) in edges else F(-1, 2))
                    for v in suffix
                    if v != u
                )
            )
            if disc > worst:
                worst = disc
    return worst


def test_inherited_label_collision():
    """Verify VERDICT.md line 24 collision failure and local-numbering repair."""
    for d in (2, 4, 6, 8):
        r = 2 * d + 1
        p = least_prime_in_interval(r**4, 2 * r**4)
        assert r**4 <= p <= 2 * r**4 and p > r
        labels = [1 + j * p for j in range(r)]
        n_host = max(labels)
        assert n_host == 1 + (r - 1) * p
        assert all(lbl % p == 1 for lbl in labels)

        # Deterministic sample of seeds spanning F_p (degrees up to 3).
        vals = [0, 1, p // 7, p // 3, p // 2, (2 * p) // 3, p - 1]
        seeds = [
            (c0, c1, c2, c3)
            for c0 in (0, p // 5, p - 1)
            for c1 in vals
            for c2 in (0, p // 5, p // 2, (4 * p) // 5)
            for c3 in (0, p // 4, (3 * p) // 4)
        ]

        # 1. Raw-label mod-p evaluation collapses EVERY seed to one identical order.
        raw_orders = {order_from_seed(labels, c, p, local_numbering=False) for c in seeds}
        assert len(raw_orders) == 1
        sole_order = next(iter(raw_orders))
        assert sole_order == tuple(labels)

        # Construct the §5.2 cut solution defeating `sole_order`.
        edges = build_cut_solution(sole_order, d)
        # Discrepancy on suffix A0 (size d) is (d-1)/2 for every vertex in A0.
        a0_disc = max_suffix_discrepancy(sole_order, edges, min_s=d)
        assert a0_disc >= F(d - 1, 2)

        # 2. Local renumbering 1..r produces many distinct orders and finds orders
        #    with strictly smaller suffix discrepancy and nonzero internal degrees.
        local_orders = [order_from_seed(labels, c, p, local_numbering=True) for c in seeds]
        unique_local = set(local_orders)
        assert len(unique_local) > 20

        best_disc = min(max_suffix_discrepancy(ord_, edges, min_s=d) for ord_ in unique_local)
        # For d=2, every 2-vertex suffix has |y_e - 1/2| = 1/2 = (d-1)/2 identically.
        if d >= 4:
            assert best_disc < F(d - 1, 2)
            # Verify some order leaves every suffix of size >= d with strictly positive min degree.
            has_pos_deg = False
            for ord_ in unique_local:
                ok = True
                for s in range(d, r + 1):
                    suf = ord_[r - s :]
                    for u in suf:
                        if sum(1 for v in suf if v != u and tuple(sorted((u, v))) in edges) == 0:
                            ok = False
                            break
                    if not ok:
                        break
                if ok:
                    has_pos_deg = True
                    break
            assert has_pos_deg
        print(
            f"  d={d} (r={r}, p={p}, n={n_host}): raw orders=1 "
            f"(A0 row disc={F(-(d - 1), 2)}, max suffix disc={a0_disc}), "
            f"local unique orders={len(unique_local)}, best suffix disc={best_disc}"
        )

    print("Inherited-label collision & local-numbering repair: verified for d in {2,4,6,8}")


def test_exact_t_wise_independence():
    """Exhaustively verify exact t-wise independence for local numbering vs collapse for raw labels."""
    r, p, t = 5, 7, 3
    labels = [1 + j * p for j in range(r)]  # all == 1 mod 7

    # Exhaustively enumerate all p^t = 343 polynomials of degree < 3 over F_7.
    all_seeds = list(product(range(p), repeat=t))
    assert len(all_seeds) == p**t

    # Raw labels: every seed gives constant priority vector -> 0-wise diversity, 1 order.
    raw_orders = {order_from_seed(labels, c, p, local_numbering=False) for c in all_seeds}
    assert len(raw_orders) == 1

    # Local numbering 1..r: every t-tuple of distinct vertices has exact uniform distribution on F_p^t.
    for triple in combinations(range(1, r + 1), t):
        dist = Counter(
            tuple(eval_poly(c, x, p) for x in triple)
            for c in all_seeds
        )
        assert len(dist) == p**t and set(dist.values()) == {1}

    # Determinism check across relabeling by an order-preserving bijection (all 343 seeds).
    other_labels = [13, 401, 99991, 100003, 555555]
    for c in all_seeds:
        ord1 = order_from_seed(labels, c, p, local_numbering=True)
        ord2 = order_from_seed(other_labels, c, p, local_numbering=True)
        pos1 = [labels.index(v) for v in ord1]
        pos2 = [other_labels.index(v) for v in ord2]
        assert pos1 == pos2

    print("Exact 3-wise independence over F_7 (343 seeds) and label-order invariance verified")


def test_downstream_coverage_and_sampling():
    """Verify downstream §6.4 coverage and §7 exact-sampling break/recovery on all 465 2-regular K7 graphs."""
    def cycle(seq):
        return frozenset(tuple(sorted(e)) for e in zip(seq, seq[1:] + seq[:1]))

    r = 7
    base_verts = tuple(range(r))
    graphs = {
        g
        for perm in permutations(base_verts)
        for g in (cycle(perm), cycle(perm[:3]) | cycle(perm[3:]))
    }
    assert len(graphs) == 465
    pairs = list(combinations(base_verts, 2))
    objects = sorted(tuple(int(e in g) for e in pairs) for g in graphs)
    pair_idx = {e: k for k, e in enumerate(pairs)}

    # Inherited global labels colliding mod p (using p=11 for exhaustive quadratic seeds,
    # and checking that p=2411 = least prime in [7^4, 2*7^4] behaves identically).
    p_real = least_prime_in_interval(r**4, 2 * r**4)
    assert p_real == 2411
    colliding_labels_real = [1 + j * p_real for j in range(r)]
    assert all(lbl % p_real == 1 for lbl in colliding_labels_real)

    p_small = 11
    colliding_labels_small = [1 + j * p_small for j in range(r)]
    assert all(lbl % p_small == 1 for lbl in colliding_labels_small)

    # All quadratic seeds over F_11 (11^3 = 1331 seeds -> bounded, <0.2s).
    # Deduplicate orders preserving first-seen canonical seed order.
    def list_orders(labels, p, local_numbering, seeds):
        seen = set()
        out = []
        idx_map = {lbl: i for i, lbl in enumerate(sorted(labels))}
        for c in seeds:
            ord_lbl = order_from_seed(labels, c, p, local_numbering=local_numbering)
            ord_idx = tuple(idx_map[lbl] for lbl in ord_lbl)
            if ord_idx not in seen:
                seen.add(ord_idx)
                out.append(ord_idx)
        return out

    # Restrict to 3-prefix deletion guard identical to inputs/checks/check_manuscript.py.
    def passes_guard(x, order):
        remaining = set(base_verts)
        residual = [2] * r
        for v in order[:3]:
            remaining.remove(v)
            for j in remaining:
                e = (v, j) if v < j else (j, v)
                residual[j] -= x[pair_idx[e]]
            if not all(abs(3 * residual[i] - (len(remaining) - 1)) <= 2 for i in remaining):
                return False
        return True

    seeds_small = list(product(range(p_small), repeat=3))
    raw_orders = list_orders(colliding_labels_small, p_small, False, seeds_small)
    assert len(raw_orders) == 1

    # Also check raw collapse at the real prime p = 2411 on a sample of seeds.
    sample_real = [(a, b, c) for a in (0, 1, 5) for b in (0, 1, 17) for c in (0, 1, 99)]
    assert len(list_orders(colliding_labels_real, p_real, False, sample_real)) == 1

    def simulate_restart_sampler(order_list):
        """Simulate full §6.4 block ranking, guard, decode/re-encode, and §7 range scan."""
        width = 2 * len(objects)  # U_block = 930 >= Z = 465 (leaves half-block unused holes)
        U0 = len(order_list) * width

        # Build block-specific edge-order rankings (matching check_manuscript.py).
        block_tables = []
        block_pos = []
        for ord_ in order_list:
            pref = ord_[:3]
            pos = {v: j for j, v in enumerate(pref)}
            edge_order = sorted(
                range(len(pairs)),
                key=lambda k: min(pos.get(v, 3) for v in pairs[k]),
            )
            ranked = sorted(objects, key=lambda x: tuple(x[k] for k in edge_order))
            block_tables.append(ranked)
            block_pos.append({x: idx for idx, x in enumerate(ranked)})

        def encode(x):
            for b, ord_ in enumerate(order_list):
                if passes_guard(x, ord_):
                    return b * width + block_pos[b][x]
            return None

        # Scan every index code in I_{U0}: decode, test guard, verify re-encode == code.
        accepted_per_obj = Counter()
        passed_before_reencode = 0
        duplicates_rejected = 0
        holes = 0
        for code in range(U0):
            b, rank = divmod(code, width)
            if rank >= len(objects):
                holes += 1
                continue
            cand = block_tables[b][rank]
            if not passes_guard(cand, order_list[b]):
                holes += 1
                continue
            passed_before_reencode += 1
            if encode(cand) != code:
                duplicates_rejected += 1
                holes += 1
                continue
            accepted_per_obj[cand] += 1
        return U0, accepted_per_obj, passed_before_reencode, duplicates_rejected, holes

    # 1. Raw-label collapsed list: simulate full I_{U0} scan.
    U0_raw, acc_raw, _, dup_raw, _ = simulate_restart_sampler(raw_orders)
    covered_raw = len(acc_raw)
    omitted_raw = len(objects) - covered_raw
    assert covered_raw == 108 and omitted_raw == 357 and dup_raw == 0
    total_acc_raw = sum(acc_raw.values())
    assert total_acc_raw == 108
    # Actual induced rejection-sampling distribution on I_{U0_raw}:
    probs_raw = {x: F(acc_raw[x], total_acc_raw) for x in objects}
    assert sum(1 for p in probs_raw.values() if p == 0) == 357
    assert sum(1 for p in probs_raw.values() if p == F(1, 108)) == 108

    # 2. Local-numbering list over F_11: simulate full I_{U0} scan with decode+re-encode.
    local_orders_all = list_orders(colliding_labels_small, p_small, True, seeds_small)
    seen_pref = set()
    local_orders = []
    for ord_ in local_orders_all:
        if ord_[:3] not in seen_pref:
            seen_pref.add(ord_[:3])
            local_orders.append(ord_)
    assert len(local_orders) >= 150  # Rich set of 3-prefixes realized by quadratic F_11 seeds.

    U0_loc, acc_loc, passed_loc, dup_loc, holes_loc = simulate_restart_sampler(local_orders)
    assert len(acc_loc) == 465  # 100% coverage restored!
    assert all(acc_loc[x] == 1 for x in objects)  # Exact 1 accepted code per graph!
    assert dup_loc > 0 and passed_loc == 465 + dup_loc  # Duplicate descriptions genuinely exercised & rejected!
    assert holes_loc + 465 == U0_loc
    total_acc_loc = sum(acc_loc.values())
    probs_loc = {x: F(acc_loc[x], total_acc_loc) for x in objects}
    assert all(p == F(1, 465) for p in probs_loc.values())  # Exact uniformity restored!

    # 3. Real prime p=2411 in [7^4, 2*7^4]: full encode/decode/re-encode coverage check.
    real_seeds = [
        (0, (b * 101) % p_real, (c * 137) % p_real)
        for b in range(1, 20)
        for c in range(20)
    ]
    real_local_all = list_orders(colliding_labels_real, p_real, True, real_seeds)
    seen_real = set()
    real_local_orders = []
    for ord_ in real_local_all:
        if ord_[:3] not in seen_real:
            seen_real.add(ord_[:3])
            real_local_orders.append(ord_)
    U0_real, acc_real, _, dup_real, _ = simulate_restart_sampler(real_local_orders)
    assert len(acc_real) == 465 and all(acc_real[x] == 1 for x in objects) and dup_real > 0

    print(
        f"Downstream coverage & sampling (465 2-regular K7 graphs, full I_U0 scan): "
        f"raw-label covers {covered_raw}/465 ({omitted_raw} omitted, uniformity broken); "
        f"local-numbering covers 465/465 (p=11: {len(local_orders)} blocks, {dup_loc} dup rejected; "
        f"p={p_real}: {len(real_local_orders)} blocks, {dup_real} dup rejected; exact 1/465 uniformity restored)"
    )


def test_appendix_b_and_or_gap():
    """Check algebraic consistency of (B.1) and Ordentlich-Roth log2(n)+O(1) gap."""
    # Exact check of (B.1) second line vs OR bound 2^{n^2} * (2^{-n} C(n, n/2))^{2n}.
    for n in (20, 40, 80, 160):
        L = log(pi * n / 2)
        log_z_asymp = n * n * log(2) - n * L + log(n) + 0.5 * log(pi / 2) - 1.0
        # Exact log of OR codeword count: 2n * log(C(n, n/2)) - n^2 log 2.
        log_or = 2 * n * log(comb(n, n // 2)) - n * n * log(2)
        gap_bits = (log_z_asymp - log_or) / log(2)
        expected_const = (log(pi / 2) - 1.0) / (2.0 * log(2))
        residual = abs((gap_bits - log2(n)) - expected_const)
        # Exact Stirling remainder in 2n log C(n,n/2) vs asymptotic is -1/(6n^2) + O(n^-4).
        assert residual < 1.0 / (n * n)
    print("Appendix B (B.1) vs Ordentlich-Roth log2(n)+O(1) gap verified for n in {20,40,80,160}")


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Run with assertions enabled.")
    test_inherited_label_collision()
    test_exact_t_wise_independence()
    test_downstream_coverage_and_sampling()
    test_appendix_b_and_or_gap()
