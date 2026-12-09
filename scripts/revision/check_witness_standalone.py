"""Solver-free replay of the rational chain inequality, cash and population bound."""

import argparse, json, hashlib, math
from fractions import Fraction as F
from decimal import Decimal, localcontext, ROUND_CEILING
from itertools import product
from pathlib import Path


def add(p, q, a=1):
    z = p.copy()
    for k, v in q.items():
        z[k] = z.get(k, 0) + a * v
    return {k: v for k, v in z.items() if v}


def mul(p, q):
    z = {}
    for a, v in p.items():
        for b, w in q.items():
            indices = list(
                product(
                    *[([i + j, abs(i - j)] if i * j else [i + j]) for i, j in zip(a, b)]
                )
            )
            for k in indices:
                z[k] = z.get(k, 0) + v * w / F(len(indices))
    return z


def basis(d, n):
    if d == 0:
        return [()]
    return [(i,) + tail for i in range(n + 1) for tail in basis(d - 1, n - i)]


def psd(q):
    # Exact Schur complements; a zero diagonal in a PSD matrix needs a zero row.
    a = [r[:] for r in q]
    for i in range(len(a)):
        if a[i][i] < 0 or (a[i][i] == 0 and any(a[i][j] for j in range(i + 1, len(a)))):
            raise ValueError("indefinite shifted Gram")
        if a[i][i]:
            for j in range(i + 1, len(a)):
                for k in range(j, len(a)):
                    a[j][k] -= a[i][j] * a[i][k] / a[i][i]


def directed(x):
    return Decimal(x.numerator) / Decimal(x.denominator)


def verify(doc):
    T, r = doc["T"], doc["r"]
    fields = {k: list(map(F, v)) for k, v in doc["fields"].items()}
    kind = doc["payoff"]
    K = F(doc["K"])
    b = F(1, 4)
    seg = (
        [(-1, K, -1, K), (K, 1, 1, -K)]
        if kind == "straddle"
        else [(-1, -b, 0, 0), (-b, 0, 1, b), (0, b, -1, b), (b, 1, 0, 0)]
    )
    if kind not in ("straddle", "butterfly"):
        raise ValueError("unknown replay payoff")
    seg = [tuple(map(F, s)) for s in seg if s[0] < s[1]]
    expected = [(i, None) for i in range(1, T)] + [(T, s) for s in seg]
    blocks = {
        (g["t"], tuple(map(F, g["segment"])) if g["segment"] else None): g
        for g in doc["blocks"]
    }
    if set(expected) != set(blocks) or len(expected) != len(doc["blocks"]):
        raise ValueError("incomplete branch set")
    field = lambda name, t: fields[f"{name}{t}"]
    max_debt = {}
    for t, segment in expected:
        d = 2 if t in (1, T) else 3
        u = {(0,) * d: F(1)}
        axes = [{tuple(int(i == j) for i in range(d)): F(1)} for j in range(d)]
        x = axes[0]
        s = x if t == 1 else axes[1]
        y = axes[-1]

        def evaluate(name, t, args, degree):
            seq = []
            for a in args:
                polys = [u, a]
                for j in range(2, degree + 1):
                    polys.append(add(mul(add(a, a), polys[-1]), polys[-2], -1))
                seq.append(polys)
            p = {}
            idx = basis(len(args), degree)
            coeff = field(name, t)
            if len(idx) != len(coeff):
                raise ValueError("field dimension")
            for k, v in zip(idx, coeff):
                term = u
                for tab, j in zip(seq, k):
                    term = mul(term, tab[j])
                p = add(p, term, v)
            return p

        residual = evaluate("phi", t, [x], r)
        if t > 1:
            residual = add(residual, evaluate("v", t, [x, s], r))
        gs = [add(u, mul(a, a), -1) for a in axes]
        maxima = [F(1)] * d
        if segment:
            lo, hi, m, c = segment
            residual = add(add(residual, s, -m), u, -c)
            gs[1] = mul(add(s, u, -lo), add({k: hi * v for k, v in u.items()}, s, -1))
            maxima[1] = (hi - lo) ** 2 / 4
        else:
            avg = {k: v / (t + 1) for k, v in add(y, s, t).items()}
            residual = add(residual, evaluate("v", t + 1, [y, avg], r), -1)
            residual = add(
                residual,
                mul(evaluate("h", t, [x] if t == 1 else [x, s], r - 1), add(y, x, -1)),
            )
        debt = F(0)
        for gram in blocks[t, segment]["grams"]:
            sub = gram["subset"]
            if len(set(sub)) != len(sub) or any(not 0 <= i < d for i in sub):
                raise ValueError("generator subset")
            idx = basis(d, (r + 1) // 2 - len(sub))
            q = [list(map(F, row)) for row in gram["Q"]]
            tau = F(gram["tau"])
            if tau < 0 or len(q) != len(idx) or any(len(row) != len(idx) for row in q):
                raise ValueError("Gram dimensions")
            if any(q[i][j] != q[j][i] for i in range(len(q)) for j in range(i)):
                raise ValueError("Gram symmetry")
            psd(
                [
                    [v + (tau if i == j else 0) for j, v in enumerate(row)]
                    for i, row in enumerate(q)
                ]
            )
            g = u
            M = F(1)
            for j in sub:
                g = mul(g, gs[j])
                M *= maxima[j]
            gq = {}
            for i, a in enumerate(idx):
                for j, k in enumerate(idx[: i + 1]):
                    gq = add(
                        gq, mul({a: F(1)}, {k: F(1)}), q[i][j] * (1 if i == j else 2)
                    )
            residual = add(residual, mul(g, gq), -1)
            debt += M * len(q) * tau
        needed = debt + sum(map(abs, residual.values()))
        max_debt[t] = max(max_debt.get(t, F(0)), needed)
        if needed > F(doc["actual"][str(t)]):
            raise ValueError("insufficient cash repair")
    for t, debt in max_debt.items():
        cash = field("phi", t)[0]
        after = float(cash + debt)
        if F(after) < cash + debt:
            after = math.nextafter(after, math.inf)
        if F(after) - cash != F(doc["actual"][str(t)]):
            raise ValueError("actual cash increment does not match outward rounding")
    samples = doc.get("samples")
    if (
        samples is not None
        and hashlib.sha256(
            json.dumps(samples, separators=(",", ":")).encode()
        ).hexdigest()
        != doc["samples_sha256"]
    ):
        raise ValueError("sample hash")
    price = F(0)
    norm = F(0)
    for t in range(1, T + 1):
        values = (
            [F.from_float(float.fromhex(row[t - 1])) for row in samples]
            if samples is not None
            else list(map(F, doc["laws"][t - 1]["x"]))
        )
        probs = (
            [F(1, len(values))] * len(values)
            if samples is not None
            else list(map(F, doc["laws"][t - 1]["p"]))
        )
        if sum(probs) != 1 or min(probs) < 0 or max(map(abs, values)) > 1:
            raise ValueError("law")
        mom = [F(0)] * (r + 1)
        for x, p in zip(values, probs):
            prev, cur = F(1), x
            for j in range(r + 1):
                mom[j] += p * prev
                prev, cur = cur, 2 * x * cur - prev
        if mom != list(map(F, doc["moments"][t - 1])):
            raise ValueError("moment mismatch")
        a = field("phi", t)
        price += sum(c * m for c, m in zip(a, mom)) + F(doc["actual"][str(t)])
        norm += sum(map(abs, a[1:]))
    with localcontext() as ctx:
        ctx.prec = 55
        ctx.rounding = ROUND_CEILING
        val = directed(price)
        if samples is not None:
            rad = (
                (
                    2
                    * (2 * T * r * directed(1 / F(doc["delta"]))).ln().next_plus()
                    / len(samples)
                )
                .sqrt()
                .next_plus()
            )
            val += rad * directed(norm)
        if Decimal(doc["objective"]) < val:
            raise ValueError("understated objective")
    return str(val)


def audit(doc, random_points=100000, starts=200):
    import numpy as np
    from numpy.polynomial import chebyshev as C

    T, r = doc["T"], doc["r"]
    rng = np.random.default_rng(2027)
    coeff = {}
    for name, v in doc["fields"].items():
        t = int(name[1:] if name[0] in "hv" else name[3:])
        d = 2 if name[0] == "v" or (name[0] == "h" and t > 1) else 1
        deg = r - int(name[0] == "h")
        a = np.zeros((deg + 1,) * d)
        for k, c in zip(basis(d, deg), v):
            a[k] = float(F(c))
        if name.startswith("phi"):
            a[0] = float(F(v[0]) + F(doc["actual"][str(t)]))
        coeff[name] = a

    def ev(name, t, *x):
        a = coeff[f"{name}{t}"]
        return C.chebval(x[0], a) if a.ndim == 1 else C.chebval2d(x[0], x[1], a)

    def payoff(s):
        return (
            abs(s - float(F(doc["K"])))
            if doc["payoff"] == "straddle"
            else np.maximum(0, 0.25 - abs(s))
        )

    def global_gap(z):
        avg = z.cumsum(1) / np.arange(1, T + 1)
        out = payoff(avg[:, -1])
        for j in range(T):
            out -= ev("phi", j + 1, z[:, j])
            if j + 1 < T:
                out -= ev("h", j + 1, z[:, j], avg[:, j]) * (z[:, j + 1] - z[:, j])
        return out

    def search(fn, lo, hi):
        x = rng.uniform(lo, hi, (starts, len(lo)))
        best = 0.0
        for i in range(0, random_points, 4096):
            best = max(
                best,
                fn(rng.uniform(lo, hi, (min(4096, random_points - i), len(lo)))).max(),
            )
        for i in range(31):
            best = max(best, fn(x).max())
            grad = []
            for e in np.eye(len(lo)) * 1e-6:
                grad.append((fn(x + e) - fn(x - e)) / 2e-6)
            g = np.array(grad).T
            x = np.clip(
                x
                + 0.15
                / (1 + i / 4)
                * g
                / np.maximum(1e-20, np.linalg.norm(g, axis=1)[:, None]),
                lo,
                hi,
            )
        return float(best)

    local = 0.0
    for block in doc["blocks"]:
        t = block["t"]
        n = 3 if 1 < t < T else 2
        lo = [-1.0] * n
        hi = [1.0] * n
        if t == T:
            lo[1], hi[1] = [float(F(a)) for a in block["segment"][:2]]

        def gap(z):
            x = z[:, 0]
            s = x if t == 1 else z[:, 1]
            v = ev("phi", t, x)
            if t > 1:
                v += ev("v", t, x, s)
            if t == T:
                return payoff(s) - v
            y = z[:, -1]
            return (
                ev("v", t + 1, y, (t * s + y) / (t + 1))
                - v
                - ev("h", t, x, s) * (y - x)
            )

        local = max(local, search(gap, lo, hi))
    return dict(local=local, global_path=search(global_gap, [-1] * T, [1] * T))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("files", nargs="+")
    parser.add_argument("--no-pgd", action="store_true")
    args = parser.parse_args()
    for f in args.files:
        doc = json.loads(Path(f).read_text())
        price = verify(doc)
        observed = {} if args.no_pgd else audit(doc)
        if any(v > 1e-15 for v in observed.values()):
            raise ValueError(observed)
        print(json.dumps(dict(file=f, objective=price, audit=observed)))
