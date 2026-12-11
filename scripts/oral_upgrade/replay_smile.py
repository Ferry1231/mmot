"""Exact stdlib verification plus independent stdlib random search and projected ascent."""

import json, random, sys, math
from pathlib import Path
from fractions import Fraction as F

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "revision"))
from check_witness_standalone import verify, basis


def audit(doc):
    T, r = doc["T"], doc["r"]
    coeff = {}
    rng = random.Random(702)
    for name, v in doc["fields"].items():
        t = int(name[3:] if name.startswith("phi") else name[1:])
        d = 2 if name[0] == "v" or name[0] == "h" and t > 1 else 1
        c = list(map(float, map(F, v)))
        if name.startswith("phi"):
            c[0] = float(F(v[0]) + F(doc["actual"][str(t)]))
        coeff[name] = list(zip(basis(d, r - int(name[0] == "h")), c))

    def ch(x):
        p = [1, x]
        while len(p) <= r:
            p.append(2 * x * p[-1] - p[-2])
        return p

    def ev(name, t, x, s):
        cs = coeff[name + str(t)]
        px = ch(x)
        if len(cs[0][0]) == 1:
            return sum(v * px[a] for (a,), v in cs)
        ps = ch(s)
        return sum(v * px[a] * ps[b] for (a, b), v in cs)

    def search(fn, bounds):
        best = 0

        def start():
            return [rng.uniform(a, b) for a, b in bounds]

        for _ in range(100000):
            best = max(best, fn(start()))
        for _ in range(200):
            z = start()
            for j in range(31):
                best = max(best, fn(z))
                g = []
                for i in range(len(z)):
                    a = z.copy()
                    b = z.copy()
                    a[i] += 1e-6
                    b[i] -= 1e-6
                    g.append((fn(a) - fn(b)) / 2e-6)
                norm = max(math.sqrt(sum(x * x for x in g)), 1e-20)
                z = [
                    min(b, max(a, x + 0.15 * d / (1 + j / 4) / norm))
                    for x, d, (a, b) in zip(z, g, bounds)
                ]
        return best

    def global_gap(z):
        s = 0
        v = abs(sum(z) / T)
        for t, x in enumerate(z, 1):
            s += x
            v -= ev("phi", t, x, s / t)
            if t < T:
                v -= ev("h", t, x, s / t) * (z[t] - x)
        return v

    local = 0
    for block in doc["blocks"]:
        t = block["t"]
        bounds = [(-1, 1)] * (3 if 1 < t < T else 2)
        if t == T:
            bounds[-1] = tuple(float(F(v)) for v in block["segment"][:2])

        def gap(z):
            x = z[0]
            s = x if t == 1 else z[1]
            v = ev("phi", t, x, s) + (ev("v", t, x, s) if t > 1 else 0)
            if t == T:
                return abs(s) - v
            y = z[-1]
            return (
                ev("v", t + 1, y, (t * s + y) / (t + 1))
                - ev("h", t, x, s) * (y - x)
                - v
            )

        local = max(local, search(gap, bounds))
    return dict(local=local, global_path=search(global_gap, [(-1, 1)] * T))


if __name__ == "__main__":
    doc = json.loads(Path(sys.argv[1]).read_text())
    price = verify(doc)
    obs = audit(doc)
    assert price == doc["objective"] and max(obs.values()) == 0
    assert not any(k in sys.modules for k in ["numpy", "scipy", "clarabel", "cvxpy"])
    print(
        json.dumps(
            dict(
                objective=price,
                **obs,
                random_points_per_box=100000,
                pgd_starts=200,
                stdlib_only=True,
            )
        )
    )
