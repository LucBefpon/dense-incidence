"""Exact finite checks for the two estimates in the audit.

Run with python3 -I -B checks/check_identities.py. No files are read or written by
the checks. The analytic estimates and the running time need separate proofs.
"""

from collections import Counter, defaultdict
from fractions import Fraction as F
from functools import lru_cache
from itertools import combinations, product
from math import comb, factorial, floor, prod


def multiply(left, right, caps):
    """Multiply sparse polynomials, truncating each degree independently."""
    result = defaultdict(F)
    for i, a in left.items():
        for j, b in right.items():
            key = tuple(x + y for x, y in zip(i, j))
            if all(k <= cap for k, cap in zip(key, caps)):
                result[key] += a * b
    return result


def formal_log(coefficients):
    """Logarithmic derivative recursion at constant term one."""
    assert coefficients[0] == 1
    result = [F(0)]
    for t in range(1, len(coefficients)):
        # Keep the empty sum rational when t is one.
        lower = sum((j * result[j] * coefficients[t-j] for j in range(1, t)), F(0))
        result.append(coefficients[t] - lower / t)
    assert all(isinstance(x, F) for x in result)
    return result


def direct_log(series, cap):
    """The independent logarithm uses powers of the nonconstant part."""
    assert series[0, 0] == 1
    tail = {i: a for i, a in series.items() if i != (0, 0)}
    power = {(0, 0): F(1)}
    result = [F(0)] * (cap + 1)
    for j in range(1, cap + 1):
        power = multiply(power, tail, (cap, 0))
        for (t, _), a in power.items():
            result[t] += F((-1)**(j-1), j) * a
    return result


def check_grades():
    """Compare the vertex calculation to three independent one-edge series."""
    cap, color = 8, 5
    alphabets = ((0, 0, 1), (-1, 0, 0, 2), (0, 1, 1, 2))
    edges = ((0, 1), (0, 2), (1, 2))
    targets = (1, 0, 0)
    means = [F(sum(a), len(a)) for a in alphabets]
    shifts = [x - y for x, y in zip(means, targets)]
    variances = [sum((y - x)**2 for y in a) / len(a) for x, a in zip(means, alphabets)]
    moment_series = [
        [F(sum(y**k for y in a), len(a) * factorial(k)) for k in range(cap + 3)]
        for a in alphabets
    ]
    # For the signless triangle C = A^{-T} diag(1/v) A^{-1}.
    inverse = [[F(1 if j in edge else -1, 2) for j in range(3)] for edge in edges]
    cov = [[sum(row[i] * row[j] / v for row, v in zip(inverse, variances))
            for j in range(3)] for i in range(3)]
    for i, e in enumerate(edges):
        for j, f in enumerate(edges):
            assert sum(cov[a][b] for a in e for b in f) == (1/variances[i] if i == j else 0)

    # Substitute z = -i s. The linear term is positive and each nonlinear
    # coefficient picks up a minus sign. All calculations use rational numbers.
    grade = [defaultdict(F) for _ in range(cap + 1)]
    ell2 = F(0)
    for (i, j), moments, delta, v in zip(edges, moment_series, shifts, variances):
        c = formal_log(moments)
        ell2 += (3*c[4]/v**2 - F(15, 2)*c[3]**2/v**3
                 + 3*c[3]*delta/v**2 - delta**2/(2*v))
        for t in range(1, cap + 1):
            for k in range(t + 3):
                powers = [0, 0, 0]
                powers[i], powers[j] = k, t + 2 - k
                grade[t][tuple(powers)] -= comb(t + 2, k) * c[t + 2]
        for index in (i, j):
            grade[1][tuple(int(k == index) for k in range(3))] += delta

    @lru_cache(None)
    def wick(key):
        if not any(key):
            return F(1)
        if sum(key) % 2:
            return F(0)
        left = list(key)
        i = next(i for i, n in enumerate(left) if n)
        left[i] -= 1
        total = F(0)
        for j in range(3):
            if left[j]:
                count = left[j]
                left[j] -= 1
                total += count * cov[i][j] * wick(tuple(left))
                left[j] += 1
        return total

    polys = [{(0, 0, 0): F(1)}]
    for t in range(1, cap + 1):
        result = defaultdict(F)
        for j in range(1, t + 1):
            terms = multiply(grade[j], polys[t-j], (3*t,) * 3)
            for key, a in terms.items():
                result[key] += j * a
        polys.append({key: a/t for key, a in result.items() if a})
    moments = [sum((a * wick(k) for k, a in p.items()), F(0)) for p in polys]
    log_coeffs = formal_log(moments)
    assert all(a == 0 for a in log_coeffs[1::2])
    assert -log_coeffs[2] == ell2 == F(-63164, 20577)

    # In edge coordinates the forms are independent N(0, 1/v). Compute the
    # exponential by powers and average each factor by scalar moments.
    one = {(0, 0): F(1)}
    scalar = mixed = one
    for raw, target, v in zip(moment_series, targets, variances):
        c = direct_log({(j, 0): a for j, a in enumerate(raw)}, cap + 2)
        edge = {(j, j+2): -c[j+2] for j in range(1, cap + 1)}
        edge[1, 1] = c[1] - target
        power = one
        series = defaultdict(F, one)
        for j in range(1, cap + 1):
            power = multiply(power, edge, (cap, 3*cap))
            for key, a in power.items():
                series[key] += a / factorial(j)
        gaussian = [F(prod(range(1, k, 2))) / v**(k//2) if k % 2 == 0 else F(0)
                    for k in range(6*cap + 1)]
        single, pair = defaultdict(F), defaultdict(F)
        for (t, h), a in series.items():
            single[t, 0] += a * gaussian[h]
            for (u, k), b in series.items():
                if max(t, u) <= color:
                    pair[t, u] += a * b * gaussian[h+k]
        scalar = multiply(scalar, single, (cap, 0))
        mixed = multiply(mixed, pair, (color, color))

    assert moments == [scalar[i, 0] for i in range(cap + 1)]
    assert log_coeffs == direct_log(scalar, cap)
    for i, j in product(range(color + 1), repeat=2):
        terms = multiply(polys[i], polys[j], (6*color,) * 3)
        value = sum((a * wick(k) for k, a in terms.items()), F(0))
        assert value == mixed[i, j]
        assert i != j or value >= 0
    print("Grades 0..8 and 36 mixed coefficients agree. ell_2 =", ell2)


def degrees(n, values):
    result = [0] * n
    for (i, j), y in zip(combinations(range(n), 2), values):
        result[i] += y
        result[j] += y
    return tuple(result)


def check_exceptions():
    missing = (-2, -1, 1, 2)
    assert sum(missing) == 0 and 0 not in missing
    bad, regular = (0, 0, 0, 2, 3), (0, 1, 1, 2)
    assert sum(bad) == len(bad)
    assert not any(degrees(3, x) == (2,)*3 for x in product(bad, repeat=3))
    counts = Counter()
    for row in product(regular, repeat=3):
        if sum(row) == 3:
            z = sum(degrees(4, row + rest) == (3,)*4
                    for rest in product(regular, regular, bad))
            counts[z] += 1
    assert counts == {0: 12, 2: 4, 6: 4}
    print("Zero at the mean on one edge and a triangle. K4 histogram", sorted(counts.items()))


def check_row():
    for m in (4, 6, 8, 10, 20):
        half = m // 2
        signs = (1,)*half + (-1,)*half
        d = [(m-1 + u)//2 for u in signs]
        chosen = tuple((1+u)//2 for u in signs)
        assert sum(chosen) == half and (sum(d)+half) % 2 == 0
        assert all(y - u*z == half-1 for y, u, z in zip(d, signs, chosen))
        cov = [[F(4, m-2) * (int(i == j) - F(1, 2*m-2)) for j in range(m)]
               for i in range(m)]
        for i, j in product(range(m), repeat=2):
            assert sum(F(1 + int(i == k)*(m-2), 4) * cov[k][j]
                       for k in range(m)) == int(i == j)
        contrast = -sum(cov[i][j]/4 for i, j in combinations(range(m), 2))
        assert contrast == F(m, 4*(m-2))
        first = second = on_event = mass = F(0)
        for a, b in product(range(half+1), repeat=2):
            p = F(comb(half, a)*comb(half, b), 2**m)
            value = F(2, (m-2)*(2*m-2)) * ((a-b)**2 - F(m, 4))
            first += p * value
            second += p * value**2
            if a+b == half:
                on_event += p * value
                mass += p
        assert first == 0 and second == F(m, 8*(m-2)**2*(m-1))
        assert on_event / mass == F(m, 4*(m-2)*(m-1)**2)
        print(f"m={m}  V={contrast}  E[V^2]={second}  E[V | row]={on_event/mass}")
        if m <= 6:
            counts = Counter(degrees(m, x) for x in product(range(2), repeat=comb(m, 2)))
            children = {}
            for x in product(range(2), repeat=m):
                if sum(x) == half:
                    key = tuple(y - u*z for y, u, z in zip(d, signs, x))
                    children[x] = counts[key]
            assert min(children.values()) > 0
            answer = len(children), sum(children.values()), children[chosen]
            assert answer == {4: (6, 14, 3), 6: (20, 1112, 70)}[m]
            print("  rows, solutions, completions of the chosen row", answer)


def check_prefixes():
    values = (-1, 0, 0, 2)
    signs = (1, -1, 1, 1, -1)
    odds = (F(1), F(2), F(1, 2), F(3, 2), F(2, 3))
    weights = [[u**y / sum(u**z for z in values) for y in values] for u in odds]

    def times(left, right):
        out = defaultdict(F)
        for i, a in left.items():
            for j, b in right.items():
                out[tuple(sorted(i+j))] += a*b
        return out

    # Keys here are lists of site indices with multiplicity.
    h = {(0,): F(2), (1, 2): F(-1), (3, 4): F(1)}
    f = {term: a/7 for term, a in times(h, h).items()}
    f[()] = F(1)
    w = {(0, 3): F(1), (2,): F(-2), (): F(1)}
    polys = [{(): F(1)}, f, times(f, w)]
    ref = defaultdict(lambda: [F(0)]*3)
    eligible = 0
    for row in product(range(4), repeat=5):
        y = [values[i] for i in row]
        if sum(a*b for a, b in zip(y, signs)) != 0:
            continue
        eligible += 1
        factor = 1 + F((2*y[0] - y[1]*y[2] + y[3]*y[4])**2, 7)
        signed = y[0]*y[3] - 2*y[2] + 1
        mass = prod(site[letter] for site, letter in zip(weights, row))
        for t in range(6):
            for j, value in enumerate((1, factor, signed*factor)):
                ref[row[:t]][j] += mass * value

    def coefficient(prefix, key):
        exponents = Counter(key)
        cur = {0: F(1)}
        for i, sign in enumerate(signs):
            nxt = defaultdict(F)
            allowed = (prefix[i],) if i < len(prefix) else range(4)
            for k, mass in cur.items():
                for letter in allowed:
                    y = values[letter]
                    nxt[k + sign*y] += mass * weights[i][letter] * y**exponents[i]
            cur = nxt
        return cur.get(0, F(0))

    tested = empty = negative = 0
    for t in range(6):
        for prefix in product(range(4), repeat=t):
            empty += int(ref[prefix][0] == 0)
            negative += int(ref[prefix][2] < 0)
            terms = {k: coefficient(prefix, k) for k in set().union(*polys)}
            for j, poly in enumerate(polys):
                assert sum(a*terms[k] for k, a in poly.items()) == ref[prefix][j]
                tested += 1
    assert (eligible, tested, empty, negative) == (176, 4095, 978, 93)
    print(tested, "prefix identities,", empty, "empty prefixes,", negative, "negative weighted sums")


def check_allocation():
    def rounded(values, offset):
        total = F(0)
        result = []
        for a in values:
            nxt = total + a + offset
            result.append(floor(nxt) - floor(total))
            total = nxt
        return result

    def split(values, demand):
        assert not demand or sum(values) >= demand
        if len(values) == 1:
            assert 0 <= demand <= max(0, values[0])
            return [demand]
        h = len(values)//2
        left = min(demand, max(0, sum(values[:h])))
        return split(values[:h], left) + split(values[h:], demand-left)

    n_round = n_split = 0
    for values in product(range(-4, 5), repeat=4):
        lower = [F(x, 3) for x in values]
        upper = [2 + abs(x) for x in lower]
        low, high = rounded(lower, -1), rounded(upper, 1)
        assert all(i <= a and j >= b for i, a, j, b in zip(low, lower, high, upper))
        assert sum(lower)-sum(low) <= 5 and sum(high)-sum(upper) <= 5
        n_round += 1
    for values in product(range(-3, 4), repeat=4):
        for demand in range(max(0, sum(values))+1):
            assert sum(split(values, demand)) == demand
            n_split += 1
    assert (n_round, n_split) == (6561, 6265)
    print(n_round, "rounding instances and", n_split, "signed allocation instances")


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Assertions must be enabled for these checks.")
    check_exceptions()
    check_grades()
    check_row()
    check_prefixes()
    check_allocation()
