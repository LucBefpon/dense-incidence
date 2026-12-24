"""Small exact corroborations. No files, network, random seeds or external packages."""

from collections import Counter, defaultdict
from fractions import Fraction as F
from functools import cache
from itertools import combinations, product
from math import ceil, comb, floor, prod


def dot(u, v):
    return sum(a * b for a, b in zip(u, v))


def inverse(matrix):
    n = len(matrix)
    rows = [list(row) + [F(i == j) for j in range(n)]
            for i, row in enumerate(matrix)]
    for i in range(n):
        # Positive definite in these two tests.
        assert rows[i][i] > 0
        rows[i] = [a / rows[i][i] for a in rows[i]]
        for j in range(n):
            if j != i:
                rows[j] = [b - rows[j][i] * a for a, b in zip(rows[i], rows[j])]
    return [row[n:] for row in rows]


def test_incidence(balanced):
    # A K4 with odds (2,1,1,1), repeated letters and skewed edges.
    r = 4
    pairs = list(combinations(range(r), 2))
    cols, alph, probs, means, cumulants = [], [], [], [], []
    for k, (i, j) in enumerate(pairs):
        a = tuple(int(h == i) + (-1 if balanced or k in (0, 4) else 1) *
                  int(h == j) for h in range(r))
        vals = [-1] * 4 + [0, 0, 1] if i == 0 else [-1, -1, 0, 2]
        values = [y + k % 3 - 1 for y in vals]
        numer = [F(2) ** (a[0] * y) for y in values]
        p = [x / sum(numer) for x in numer]
        mu = dot(values, p)
        assert mu == k % 3 - 1
        v, k3, m4 = [dot(p, [(x - mu) ** n for x in values]) for n in (2, 3, 4)]
        cols.append(a)
        alph.append(values)
        probs.append(p)
        means.append(int(mu))
        cumulants.append((v, k3, m4 - 3 * v * v))

    def degrees(k, letters):
        return tuple(sum(cols[h][i] * alph[h][t] for h, t in enumerate(letters, k))
                     for i in range(r))

    target = tuple(dot(row, means) for row in zip(*cols))
    w = F(2) ** target[0] / prod(sum(F(2) ** (a[0] * y) for y in vs)
                               for a, vs in zip(cols, alph))
    indices = [range(len(vs)) for vs in alph]
    counts = Counter()
    for string in product(*indices):
        if degrees(0, string) == target:
            counts[string[:3]] += 1
            assert prod(p[i] for p, i in zip(probs, string)) == w
    assert counts
    residual = defaultdict(F)
    for string in product(*indices[3:]):
        residual[degrees(3, string)] += prod(p[i] for p, i in zip(probs[3:], string))
    admissible = {}
    for x in product(*indices[:3]):
        rem = tuple(a - b for a, b in zip(target, degrees(0, x)))
        if rem[0]:
            continue
        p = prod(t[i] for t, i in zip(probs, x))
        assert p * residual[rem] == w * counts[x]
        shift = tuple(dot(row[3:], means[3:]) - b for row, b in zip(zip(*cols), rem))
        assert shift[1:] == tuple(cols[e][e + 1] * (alph[e][x[e]] - means[e])
                                  for e in range(3))
        admissible[x] = (p, [alph[e][i] for e, i in enumerate(x)])

    # Test Laurent coefficient extraction including empty prefixes, negative
    # exponents, repeated values, signed coefficients and 0**0.
    prefixes = 0
    poly = [(F(-1, 3), (2, 1, 0)), (F(2, 7), (0, 0, 1)), (F(1), (0, 0, 0))]
    for length in range(4):
        for prefix in product(*indices[:length]):
            direct = sum(p * sum(c * prod(y ** n for y, n in zip(vs, powers))
                                 for c, powers in poly)
                         for x, (p, vs) in admissible.items() if x[:length] == prefix)
            via_coeff = F()
            for c, powers in poly:
                arr = {0: c}
                for k, n in enumerate(powers):
                    dest = defaultdict(F)
                    for s, val in arr.items():
                        for a in ([prefix[k]] if k < length else indices[k]):
                            y = alph[k][a]
                            dest[s + cols[k][0] * y] += val * probs[k][a] * y ** n
                    arr = dest
                via_coeff += arr[target[0]]
            assert direct == via_coeff
            prefixes += 1

    # Compare (2.11) with direct Gaussian moments in the coordinate basis.
    q = [[sum(e[i] * e[j] * v for e, (v, _, _) in zip(cols, cumulants)) + int(balanced)
          for j in range(r)] for i in range(r)]
    C = [[u - F(int(balanced), r * r) for u in row] for row in inverse(q)]

    def cov(a, b):
        return dot(a, [dot(row, b) for row in C])

    @cache
    def gauss(ids):
        if not ids:
            return 1
        return sum(C[ids[0]][j] * gauss(ids[1:k] + ids[k+1:])
                   for k, j in enumerate(ids[1:], 1))

    def power(a, n):
        return [(idx, prod(a[j] for j in idx)) for idx in product(range(r), repeat=n)
                if all(a[j] for j in idx)]

    cubic, constant = [], F()
    for a, (_, k3, k4) in zip(cols, cumulants):
        cubic.extend((ids, -k3 * c / 6) for ids, c in power(a, 3))
        constant += sum(k4 * c * gauss(ids) / 24 for ids, c in power(a, 4))

    def ell2(delta):
        # Strip i from the grade-one part and include i^2 below.
        terms = cubic + power(delta, 1)
        return constant - sum(c * d * gauss(i + j)
                              for i, c in terms for j, d in terms) * F(1, 2)

    base = ell2((0,) * r)
    delta = (2, -1, -1, 0)
    linear = sum(k3 * cov(a, delta) * cov(a, a) / 2
                 for a, (_, k3, _) in zip(cols, cumulants))
    assert linear and ell2(delta) == base + linear - cov(delta, delta) / 2
    print('K4', 'balanced' if balanced else 'mixed', 'strings', prod(map(len, alph)),
          'solutions', counts.total(), 'admissible', len(admissible), 'prefixes', prefixes,
          'grade-two cross term', linear)


def test_examples():
    rows = [v for v in product(range(2), repeat=4) if sum(v) == 2]
    tables = Counter(t[1] for t in product(rows, repeat=4)
                     if t[0] == (1, 1, 0, 0) and all(sum(col) == 2 for col in zip(*t)))
    assert sorted(tables.values()) == [1, 2, 2, 2, 2, 6] and tables.total() * 6 == 90
    assert not any(a+b == b+c == a+c == 2 for a, b, c in product([0, 0, 0, 2, 3], repeat=3))
    for d in (2, 4, 6, 8):
        edges = [(i, d+j) for i in range(d) for j in range(d+1) if i != j]
        edges.extend((d+i, d+i+1) for i in range(0, d, 2))
        assert Counter(i for e in edges for i in e) == {i: d for i in range(2*d+1)}
        assert all(j >= d for i, j in edges)
    for m in (4, 6, 8, 10, 12):
        tau = (1,) * (m//2) + (-1,) * (m//2)
        off = F(-4, (m-2)*(2*m-2))
        second, admissible = F(), 0
        for signs in product((1, -1), repeat=m):
            # 2 Delta_j = tau_j * signs_j.
            v = -off * (dot(tau, signs)**2 - m) / 8
            second += v*v
            admissible += sum(signs) == 0
            if signs == tau:
                assert v == F(m, 4*(m-2))
        assert second / 2**m == comb(m, 2) * off**2 / 16
        assert admissible == comb(m, m//2)
    print('Examples: 90 tables, empty triangle, four cuts, five rare-row orders')


def test_allocations():
    def distribute(total, signed):
        if len(signed) == 1:
            return [total]
        split = len(signed) // 2
        left = min(total, max(0, sum(signed[:split])))
        return distribute(left, signed[:split]) + distribute(total-left, signed[split:])

    def rounded(seq, step):
        partial = F()
        out = []
        for value in seq:
            new = partial + value + step
            out.append(floor(new) - floor(partial))
            partial = new
        return out

    tested = 0
    # Rational lower, true size, rational upper. Include negative totals and empty leaves.
    cases = [(F(a, 3), z, z + F(b, 5)) for a, z, b in
             [(-8, 0, 3), (-4, 2, 0), (0, 0, 7), (3, 1, 2), (11, 4, 1), (15, 5, 3)]]
    for children in product(cases, repeat=4):
        low, counts, high = zip(*children)
        signed, upper = rounded(low, -1), rounded(high, 1)
        assert all(l <= a <= z <= b <= u for l, a, z, b, u in
                   zip(signed, low, counts, high, upper))
        for L in range(1 + max(0, sum(signed))):
            demands = distribute(L, signed)
            assert sum(demands) == L
            front, back = 0, L
            image = set()
            for z, d, u in zip(counts, demands, upper):
                assert 0 <= d <= z <= u
                for j in [*range(d), *range(u - z + d, u)]:
                    k = front + j if j < d else back + j - d
                    assert k not in image and 0 <= k < sum(upper)
                    image.add(k)
                front += d
                back += u - d
            assert len(image) == sum(counts) and set(range(L)) <= image
            tested += 1
    print('Signed allocations and front/tail placements', tested)


def test_bits():
    for m in range(2, 129):
        survivors = [0]
        for k in range(1, 65):
            states = [2 * c + b for c in survivors for b in (0, 1)]
            if len(states) >= m:
                assert states[:m] == list(range(m))
                states = [c - m for c in states[m:]]
            survivors = states
            assert survivors == list(range(2**k % m))
    print('Fast Dice Roller ranges 2..128, depths 1..64')


def test_terminal():
    # A synthetic residual with s=4, C14=1, Dt=6, Q0=14 and sum p(x)=1/2.
    # The child scales times the chosen child masses are integral, including 0.
    weights = (F(1, 4), F(1, 8), F(1, 8))
    delta3 = F(1, 3 * 2**14)
    delta4 = F(1, 5 * 2**14)
    A3, A4 = 6**3 * delta3, 6**4 * delta4
    checked = 0
    for h in (32, 128, 1024):
        for ps in product((F(0), F(1, 4), F(1)), repeat=3):
            total = h * dot(weights, ps)
            for signs in product((-1, 0, 1), repeat=3):
                lower, upper = [], []
                for p, s, w in zip(ps, signs, weights):
                    approx = p + s * delta3
                    l = ceil(h * w * (approx - delta3 - A3))
                    u = floor(h * w * (approx + delta3 + A3))
                    assert l <= ceil(h * w * (p - A3)) <= h*w*p
                    assert u >= floor(h * w * (p + A3)) >= h*w*p
                    lower.append(l)
                    upper.append(u)
                assert sum(lower) >= ceil(total - h*A4)
                assert sum(upper) <= floor(total + h*A4)
                checked += 1
    print('Terminal rounding, including zero child mass', checked)


if __name__ == '__main__':
    test_incidence(True)
    test_incidence(False)
    test_examples()
    test_allocations()
    test_terminal()
    test_bits()
