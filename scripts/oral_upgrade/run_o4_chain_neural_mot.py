"""Paired comparison, evaluating identical learned weights with local and full-path covers."""

from campaign import F, np, pd, save, parallel
from chain_neural import train, local_bound, full_payoff_upper, boxes
from bench import population, model, payoff
from r3_laws import mixture, samples
from r3_pareto import static_price
from mmot_sos.certifier import certify_neural, coefficients, audit_function, upper_float
from mmot_sos.marginals import sample_moments
from common import fit
from itertools import product
from time import perf_counter
from numpy.polynomial import chebyshev as C
import json


def setting(f):
    return (
        ("H1", "huber")
        if f == "S1"
        else (f, "straddle" if f == "H1-cont" else "butterfly")
    )


def neural(f, t, n, seed, pen, width, tune=False):
    fam, kind = setting(f)
    cap = 0.25 if kind == "butterfly" else 0.925 if kind == "huber" else 1.0
    laws, b = mixture(fam, t)
    data = samples(fam, t, n, seed) if n else None
    tic = perf_counter()
    net = train(t, kind, laws, b, data, seed, pen, width)
    raw = static_price(fam, t, net, data)
    solve = perf_counter() - tic
    tic = perf_counter()
    row = local_bound(net, raw, t, kind, n, pgd=not tune)
    blocks = row.pop("blocks")
    verify = perf_counter() - tic
    base = dict(
        family=f,
        T=t,
        n=n,
        seed=seed,
        penalty=pen,
        width=width,
        steps=2000,
        solve_seconds=solve,
        status="trained",
        r=0,
    )
    local = (
        base
        | row
        | dict(
            method="chain_neural",
            capped_cert_value=min(cap, row["cert_value"]),
            verify_seconds=verify,
            block_ledger=json.dumps(blocks),
            payoff_cap=cap,
        )
    )
    if tune:
        return local
    tic = perf_counter()
    full = certify_neural(
        net,
        raw,
        t,
        0,
        n or None,
        F(1, 20),
        33,
        lambda lo, hi: full_payoff_upper(kind, lo, hi),
    )
    price = upper_float(F(full["certified_decimal"]))
    return [
        local,
        base
        | dict(
            method="full_path_neural_same_weights",
            raw_value=float(raw),
            certified_decimal=full["certified_decimal"],
            cert_value=price,
            capped_cert_value=min(cap, price),
            repair=float(full["grid_repair"]),
            stat_margin=float(full["statistical_margin"]),
            local_pgd=row["local_pgd"],
            full_spectral=float(full["lipschitz_bound"]),
            grid_nodes=33**t,
            verify_seconds=perf_counter() - tic,
            payoff_cap=cap,
        ),
    ]


def poly_pgd(m, raw, kind):
    st = dict(model=m, w=raw["w"])
    p = {key: coefficients(st, *key) for key in m.fields}

    def ev(key, x, s):
        q = p[key]
        return C.chebval(x, q) if q.ndim == 1 else C.chebval2d(x, s, q)

    vals = []
    for j, seg in boxes(m.T, kind):

        def gap(z):
            x = z[:, 0]
            s = x if j == 1 else z[:, 1]
            v = -ev(("phi", j), x, s)
            if j > 1:
                v -= ev(("v", j), x, s)
            if seg:
                return v + payoff(kind, x, s, m.T)
            y = z[:, -1]
            return (
                v
                + ev(("v", j + 1), y, (j * s + y) / (j + 1))
                - ev(("h", j), x, s) * (y - x)
            )

        bounds = (
            [(-1, 1)]
            + ([] if j == 1 else [seg or (-1, 1)])
            + ([] if seg else [(-1, 1)])
        )
        vals.append(
            audit_function(
                gap,
                [float(a) for a, b in bounds],
                [float(b) for a, b in bounds],
                np.random.default_rng(761 + j),
                100000,
                200,
            )
        )
    return max(vals)


def polynomial(job):
    f, t, r, n, seed, method = job
    fam, kind = setting(f)
    cap = F(37, 40) if f == "S1" else F(1, 4) if f == "H2a" else F(1)
    mom = sample_moments(samples(fam, t, n, seed), r) if n else population(fam, t, r)
    m = model(t, r, kind, method, "cheb_l1_robust" if n else "exact")
    rec, raw, cert = fit(m, mom, cap, n or None)
    if raw is not None:
        rec["local_pgd"] = poly_pgd(m, raw, kind)
    return [
        dict(
            family=f,
            T=t,
            r=r,
            n=n,
            seed=i,
            method=method,
            reused_exact=not n and i > 0,
            **rec,
        )
        for i in ([seed] if n else range(10))
    ]


def tune(job):
    return neural(*job, tune=True)


def compare(job):
    return neural(*job)


if __name__ == "__main__":
    fam = ["H1-cont", "H2a", "S1"]
    tuning = list(
        parallel(
            tune, list(product(fam, [3, 4], [0], [0], [50, 200, 1000], [16, 32])), 24
        )
    )
    d = pd.DataFrame(tuning)
    d["selected"] = False
    d.loc[d.groupby(["family", "T"]).cert_value.idxmin(), "selected"] = True
    save(d, "o4_chain_neural_tuning.csv")
    jobs = [
        (r.family, int(r["T"]), n, i, int(r.penalty), int(r.width))
        for _, r in d[d.selected].iterrows()
        for n, i in product([0, 5000], range(10))
    ]
    rows = []
    for group in parallel(compare, jobs, 32):
        rows += group
        if len(rows) % 20 == 0:
            save(rows, "o4_chain_neural_comparison.csv")
    jobs = [
        (f, t, r, n, i, m)
        for f, t, r, n, m in product(
            fam, [3, 4], [6, 8], [0, 5000], ["schmudgen", "lp0"]
        )
        for i in (range(10) if n else [0])
    ]
    for group in parallel(polynomial, jobs, 32):
        rows += group
    save(rows, "o4_chain_neural_comparison.csv")
