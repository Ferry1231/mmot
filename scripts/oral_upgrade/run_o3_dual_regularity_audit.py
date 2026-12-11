"""Per-date derivative measurements and grid-refined backward concave envelopes."""

from campaign import F, np, pd, save, parallel
from bench import laws, model, population, payoff
from common import fit
from itertools import product
from numpy.polynomial import chebyshev as C
from mmot_sos.certifier import coefficients


def concave_values(x, v):
    hull = []
    for j in range(len(x)):
        while len(hull) > 1:
            a, b = hull[-2:]
            if (v[b] - v[a]) * (x[j] - x[b]) >= (v[j] - v[b]) * (x[b] - x[a]):
                break
            hull.pop()
        hull.append(j)
    return np.interp(x, x[hull], v[hull])


def envelope(ph, t, n):
    x = np.linspace(-1, 1, n)
    h = 2 / (n - 1)
    xx, ss = np.meshgrid(x, x, indexing="ij")
    v = payoff("huber", xx, ss, t) - C.chebval(xx, ph[-1])
    rows = []
    for j in range(t - 1, -1, -1):
        rows.append(
            dict(
                date=j + 1,
                grid=n,
                envelope_xx=np.max(abs(np.diff(v, n=2, axis=0))) / h**2,
                envelope_ss=np.max(abs(np.diff(v, n=2, axis=1))) / h**2,
            )
        )
        if j == 0:
            break
        z = (j * ss + xx) / (j + 1)
        nxt = np.array([np.interp(z[i], x, v[i]) for i in range(n)])
        v = np.column_stack([concave_values(x, col) for col in nxt.T]) - C.chebval(
            xx, ph[j - 1]
        )
    return rows


def eval_job(job):
    f, t, r = job
    fam = "H1" if f == "S1" else f
    kind = "huber" if f == "S1" else "butterfly" if f == "H2a" else "straddle"
    m = model(t, r, kind, "schmudgen", weight=1e-5)
    rec, raw, cert = fit(m, population(fam, t, r), 1)
    if raw is None or cert.get("status") != "verified":
        return [dict(family=f, T=t, r=r, status=rec["status"])], []
    st = {"model": m, "w": cert["w"]}
    ph = [coefficients(st, "phi", j + 1) for j in range(t)]
    atoms = laws(fam, t)
    rows = []
    grid = np.cos(np.linspace(0, np.pi, 129))
    sums = {F(0)}
    for j in range(t):
        u = coefficients(st, "v", j + 1) if j else None
        hedge = coefficients(st, "h", j + 1) if j + 1 < t else None
        paths = [(x, (v + x) / (j + 1)) for x in atoms[j].exact_x for v in sums]
        sums = {v + x for x in atoms[j].exact_x for v in sums}
        for domain in ["full", "support"]:
            if domain == "full":
                x, s = np.meshgrid(grid, grid, indexing="ij")
                x = x.ravel()
                s = s.ravel()
            else:
                xy = np.array(list(set(paths)), float)
                if fam == "H1-cont":
                    # All paths in the Cartesian product of the dated support bands.
                    partial = np.cos(np.linspace(0, np.pi, 17)) / 25
                    ax, other = np.meshgrid(partial, partial)
                    x = (xy[:, 0, None] + ax.ravel()).ravel()
                    s = (xy[:, 1, None] + (j * other + ax).ravel() / (j + 1)).ravel()
                else:
                    x, s = xy.T
            if u is not None:
                dx, ds = [C.chebder(u, axis=i) for i in (0, 1)]
                ux, us = [C.chebval2d(x, s, q) for q in (dx, ds)]
                xx, xs, ss = [
                    C.chebval2d(x, s, q)
                    for q in (
                        C.chebder(dx, axis=0),
                        C.chebder(dx, axis=1),
                        C.chebder(ds, axis=1),
                    )
                ]
                grad = np.max(np.hypot(ux, us))
                hess = np.max((abs(xx + ss) + np.hypot(xx - ss, 2 * xs)) / 2)
            else:
                grad = hess = 0.0
            dh = (
                0
                if hedge is None
                else np.max(
                    abs(
                        C.chebval(x, C.chebder(hedge))
                        if hedge.ndim == 1
                        else C.chebval2d(x, s, C.chebder(hedge, axis=0))
                    )
                )
            )
            rows.append(
                dict(
                    family=f,
                    T=t,
                    r=r,
                    date=j + 1,
                    domain=domain,
                    grid_points=len(x),
                    alpha_d1=np.max(abs(C.chebval(x, C.chebder(ph[j])))),
                    alpha_d2=np.max(abs(C.chebval(x, C.chebder(ph[j], 2)))),
                    U_grad=grad,
                    U_hess=hess,
                    h_dx=dh,
                    alpha_l1=sum(abs(ph[j][1:])),
                    status=rec["status"],
                    cert_value=rec["cert_value"],
                    repair=rec["repair"],
                )
            )
    env = (
        [
            dict(family=f, T=t, r=r, **v)
            for n in (33, 65, 129)
            for v in envelope(ph, t, n)
        ]
        if f == "S1"
        else []
    )
    return rows, env


if __name__ == "__main__":
    rows = []
    env = []
    for d, e in parallel(
        eval_job,
        list(product(["S1", "H1", "H1-cont", "H2a"], [2, 3, 4, 6, 8], [6, 8, 10])),
        24,
    ):
        rows += d
        env += e
    save(rows, "o3_per_date.csv")
    save(env, "o3_concave_envelopes.csv")
    g = pd.DataFrame(rows).groupby(["family", "T", "r", "domain"])
    save(
        g.agg(
            max_alpha_d1=("alpha_d1", "max"),
            sum_alpha_d1=("alpha_d1", "sum"),
            max_alpha_d2=("alpha_d2", "max"),
            max_U_grad=("U_grad", "max"),
            max_U_hess=("U_hess", "max"),
            max_h_dx=("h_dx", "max"),
            sum_alpha_l1=("alpha_l1", "sum"),
            status=("status", "first"),
            cert_value=("cert_value", "first"),
        ).reset_index(),
        "o3_dual_regularity.csv",
    )
