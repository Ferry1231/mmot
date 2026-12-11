"""A posteriori verification on stored binary floats, independent of solver tolerances."""

from decimal import Decimal, localcontext, ROUND_CEILING
from fractions import Fraction as F
from math import lcm
import numpy as np
from numpy.polynomial import chebyshev as C


def upward(x):
    with localcontext() as ctx:
        ctx.prec = 55
        ctx.rounding = ROUND_CEILING
        return Decimal(x.numerator) / Decimal(x.denominator)


def upper_float(x):
    val = float(x)
    return np.nextafter(val, np.inf) if F(val) < x else val


def eig_shift(matrix):
    # The eigensolver proposes a shift. An exact dyadic Cholesky residual
    # independently proves Q >= -tau I even if that proposal was optimistic.
    if not np.array_equal(matrix, matrix.T) or not np.isfinite(matrix).all():
        raise ValueError("Gram must be finite and symmetric")
    lam = float(np.linalg.eigvalsh(matrix)[0])
    norm = np.linalg.norm(matrix)
    tau = max(0.0, -lam + 1e-12 * norm)
    if norm == 0:
        return F(0)
    for _ in range(6):
        try:
            L = np.linalg.cholesky(matrix + tau * np.eye(len(matrix)))
            break
        except np.linalg.LinAlgError:
            tau = max(np.nextafter(tau, np.inf) * 2, np.spacing(norm) * len(matrix))
    else:
        raise ArithmeticError("could not factor shifted Gram")

    def dyadic(a):
        pairs = [float(x).as_integer_ratio() for x in a.flat]
        den = max(b for _, b in pairs)
        return np.array([i * (den // j) for i, j in pairs], dtype=object).reshape(
            a.shape
        ), den

    lin, dl = dyadic(L)
    mat, dm = dyadic(matrix)
    den = lcm(dl * dl, dm)
    diff = mat * (den // dm) - (lin @ lin.T) * (den // (dl * dl))
    # Gershgorin lower bound on Q-LLᵀ.
    debt = max(
        sum(abs(x) for x in row) - abs(row[i]) - row[i] for i, row in enumerate(diff)
    )
    return max(F(tau), F(debt, den))


def block_margin(block, w, Qs, ledger=None):
    terms = [block.transform.exact(w[block.local])]
    extra = F(0)
    if len(Qs) != len(block.grams):
        raise ValueError("incomplete Gram decomposition")
    for g, Q in zip(block.grams, Qs):
        q = len(g.basis)
        Q = np.asarray(Q, dtype=np.float64)
        if Q.shape != (q, q):
            raise ValueError("Gram dimension mismatch")
        v, den = g.transform.exact(Q[np.triu_indices(q)])
        terms.append((-v, den))
        tau = eig_shift(Q)
        extra += g.maximum * q * tau
        if ledger is not None:
            ledger["grams"].append(
                dict(
                    subset=g.subset,
                    q=q,
                    maximum=str(g.maximum),
                    tau=str(upward(tau)),
                    tau_exact=str(tau),
                )
            )
    den = lcm(
        *(d for _, d in terms), *(F(x).denominator for x in block.constant.values())
    )
    residual = sum(v * (den // d) for v, d in terms)
    for k, v in block.constant.items():
        residual[block.rows[k]] += int(v * den)
    error = F(sum(abs(x) for x in residual), den)
    if ledger is not None:
        ledger["residual_cheb_l1"] = str(upward(error))
    return extra + error


def certify(
    model,
    strategy,
    moments,
    n=None,
    delta=0.05,
    holdout=None,
    details=False,
    strict_audit=False,
):
    try:
        return _certify(
            model, strategy, moments, n, delta, holdout, details, strict_audit
        )
    except (ValueError, ArithmeticError, np.linalg.LinAlgError) as exc:
        if not strict_audit:
            raise
        return dict(status="verification_failed", reason=str(exc), fallback=False)


def _certify(model, strategy, moments, n, delta, holdout, details, strict_audit):
    """Use exact rational moments, or empirical moments evaluated on exact binary samples."""
    if len(strategy["Q"]) != len(model.blocks):
        raise ValueError("incomplete block list")
    w = np.array(strategy["w"], dtype=np.float64, copy=True)
    if w.shape != (model.w.size,) or not np.isfinite(w).all():
        raise ValueError("invalid strategy coefficients")
    if model.mode not in ("exact", "empirical_unreg") and (
        n is None or n <= 0 or not 0 < delta < 1
    ):
        raise ValueError(
            "statistical certification requires a sample size and confidence level"
        )
    repairs = {}
    diagnostics = []
    ledgers = []
    for b, Qs in zip(model.blocks, strategy["Q"]):
        ledger = dict(date=b.t, kind=b.kind, grams=[]) if details else None
        margin = (
            model.control_margin(b, w)
            if hasattr(model, "control_margin")
            else block_margin(b, w, Qs, ledger)
        )
        if ledger is not None:
            ledger["margin_exact"] = str(margin)
        if details:
            ledgers.append(ledger)
        name = "L" if b.kind.startswith("deriv") else "phi"
        key = (name, b.t)
        repairs[key] = max(repairs.get(key, F(0)), margin)
        diagnostics.append(str(upward(margin)))
    actual = {}
    for key, margin in repairs.items():
        j = model.fields[key][0][0]
        before = F(w[j])
        w[j] = upper_float(before + margin)
        actual[key] = F(w[j]) - before
    exact = F(0)
    ls = F(0)
    energy = F(0)
    used = holdout if model.mode == "sample_split" else moments
    if used is None or np.shape(used) != (model.T, model.r + 1):
        raise ValueError("invalid evaluation moments")
    if strict_audit and any(
        not isinstance(v, (F, int, np.integer))
        for v in np.asarray(used, dtype=object).flat
    ):
        raise ValueError("strict audit requires exact rational moments")
    for t, row in enumerate(model.canonical_moments(used), 1):
        coef = [F(c) for c in w[model.fields["phi", t][0]]]
        if abs(F(row[0]) - 1) > F(1, 10**12):
            raise ValueError("expected probability moments")
        exact += coef[0] + sum(a * F(m) for a, m in zip(coef[1:], row[1:]))
        l1 = sum(abs(a) for a in coef[1:])
        ls += l1
        energy += (2 * l1) ** 2
    with localcontext() as ctx:
        ctx.prec = 55
        ctx.rounding = ROUND_CEILING
        obj = upward(exact)
        allowance = Decimal(0)
        radius = Decimal(0)
        if model.mode in ("cheb_l1_robust", "lipschitz_w1", "sample_split"):
            # Decimal ln and sqrt are correctly rounded to nearest. Move outward.
            D = upward(1 / (F(str(delta)) if strict_audit else F(delta)))
            if model.mode == "sample_split":
                width2 = upward(energy)
                allowance = (D.ln().next_plus() * width2 / (2 * n)).sqrt().next_plus()
            else:
                scale = model.T * (model.r if model.mode == "cheb_l1_robust" else 1)
                radius = (2 * (2 * scale * D).ln().next_plus() / n).sqrt().next_plus()
                norm = (
                    ls
                    if model.mode == "cheb_l1_robust"
                    else sum(
                        F(w[model.fields["L", t][0][0]]) for t in range(1, model.T + 1)
                    )
                )
                allowance = radius * upward(norm)
            obj += allowance
    audit = {}
    if strict_audit:
        cash = sum(v for (name, _), v in actual.items() if name == "phi")
        audit = dict(
            status="verified",
            fallback=False,
            raw_exact=str(exact - cash),
            repaired_exact=str(exact),
            repair_actual_exact=str(cash),
            repair_ledger=[
                dict(field=k[0], date=k[1], delta=str(v), actual=str(actual[k]))
                for k, v in repairs.items()
            ],
            stat_margin=str(allowance),
            radius_upper=str(radius),
            decimal_rounding_exact=str(F(obj) - exact - F(allowance)),
        )
    return dict(
        **audit,
        w=w,
        model=model,
        objective=str(obj),
        block_margins=diagnostics,
        block_details=ledgers,
        repair=float(sum(v for (name, _), v in repairs.items() if name == "phi")),
        l1=float(ls),
    )


def coefficients(strategy, name, t):
    model = strategy["model"]
    ix, exponents = model.fields[name, t]
    shape = tuple(1 + max(e[k] for e in exponents) for k in range(len(exponents[0])))
    arr = np.zeros(shape)
    for i, k in zip(ix, exponents):
        arr[k] = strategy["w"][i]
    return arr


def bernstein_coefficients(strategy, name, t):
    """Control points on [0,1] for a policy fitted in Bernstein coordinates."""
    from .bases import transform_tensor

    if strategy["model"].basis != "bernstein":
        raise ValueError("expected a [0,1] strategy")
    coeff = coefficients(strategy, name, t)
    net = transform_tensor(np.vectorize(F, otypes=[object])(coeff), "chebyshev")
    return net * (2 if name in ("h", "L") else 1)


def derivative_norm(strategy):
    model = strategy["model"]
    result = 0.0
    for t in range(1, model.T + 1):
        deriv = C.chebder(coefficients(strategy, "phi", t))
        roots = C.chebroots(C.chebder(deriv))
        knots = np.r_[
            -1.0, 1.0, roots.real[(abs(roots.imag) < 1e-10) & (abs(roots.real) < 1)]
        ]
        result += max(abs(C.chebval(knots, deriv)))
    return result * (2 if model.basis == "bernstein" else 1)


def audit_function(f, lo, hi, rng, n_random, n_pgd, steps=30):
    """Random search followed by multi-start projected ascent of the signed violation."""
    lo, hi = np.asarray(lo), np.asarray(hi)
    best = -np.inf
    for start in range(0, n_random, 4096):
        x = rng.uniform(lo, hi, (min(4096, n_random - start), len(lo)))
        best = max(best, float(max(f(x))))
    x = rng.uniform(lo, hi, (n_pgd, len(lo)))
    for step in range(steps):
        best = max(best, float(max(f(x))))
        grad = np.zeros_like(x)
        for j in range(len(lo)):
            h = np.zeros(len(lo))
            h[j] = 1e-6
            grad[:, j] = (f(x + h) - f(x - h)) / (2e-6)
        x = np.clip(
            x
            + (0.15 / (1 + step / 4))
            * grad
            / np.maximum(np.linalg.norm(grad, axis=1, keepdims=True), 1e-20),
            lo,
            hi,
        )
    return max(0.0, best, float(max(f(x))))


def audit_violation(strategy, domain=None, n_random=100000, n_pgd=200):
    model = strategy["model"]
    T, K = model.T, float(model.K)
    payoff_scale = float(model.payoff_scale)
    if domain is None:
        bounds = np.tile([-1.0, 1.0], (T, 1))
    else:
        bounds = np.asarray(domain, float)
        if bounds.shape == (2,):
            bounds = np.tile(bounds, (T, 1))
        if model.basis == "bernstein":
            bounds = 2 * bounds - 1
        if (
            bounds.shape != (T, 2)
            or not np.all((bounds >= -1) & (bounds <= 1))
            or np.any(bounds[:, 0] > bounds[:, 1])
        ):
            raise ValueError("expected a sub-box of the certified trajectory domain")
    polys = {k: coefficients(strategy, *k) for k in model.fields}

    def val(name, t, x, s=None):
        p = polys[name, t]
        return C.chebval(x, p) if p.ndim == 1 else C.chebval2d(x, s, p)

    rng = np.random.default_rng(2027)

    def global_gap(paths):
        S = np.cumsum(paths, axis=1) / np.arange(1, T + 1)
        gap = payoff_scale * model.terminal_value(paths[:, -1], S[:, -1])
        for j in range(T):
            x = paths[:, j]
            gap -= val("phi", j + 1, x)
            if j + 1 < T and not model.univariate:
                gap -= val("h", j + 1, x, S[:, j]) * (paths[:, j + 1] - x)
        return gap

    glob = audit_function(global_gap, bounds[:, 0], bounds[:, 1], rng, n_random, n_pgd)
    margins = []
    for b in model.blocks:
        if b.kind.startswith("dense"):
            continue
        t = b.t
        state = bounds[t - 1]
        running = bounds[:t].mean(axis=0)
        box = [state]
        if t > 1 and not model.univariate and not b.kind.startswith("deriv"):
            box.append(running)
        if t < T and not model.univariate and not b.kind.startswith("deriv"):
            box.append(bounds[t])
        lo, hi = np.asarray(box).T.copy()
        if b.kind in model.branches:
            left, right, *_ = model.branches[b.kind]
            axis = 0 if model.univariate else 1
            lo[axis] = max(float(left), lo[axis])
            hi[axis] = min(float(right), hi[axis])
        if np.any(lo > hi):
            continue

        def local(z):
            x = z[:, 0]
            if b.kind.startswith("deriv"):
                return -val("L", t, x) - (
                    1 if b.kind.endswith("+") else -1
                ) * C.chebval(x, C.chebder(polys["phi", t]))
            if model.univariate:
                return payoff_scale * abs(x - K) / T - val("phi", t, x)
            s = x if t == 1 else z[:, 1]
            lhs = val("phi", t, x)
            if t > 1:
                lhs += val("v", t, x, s)
            if t == T:
                return payoff_scale * model.terminal_value(x, s) - lhs
            y = z[:, -1]
            return (
                val("v", t + 1, y, (t * s + y) / (t + 1))
                - lhs
                - val("h", t, x, s) * (y - x)
            )

        margins.append(audit_function(local, lo, hi, rng, n_random, n_pgd))
    return dict(local=max(margins, default=0.0), global_path=glob)


def certify_neural(net, raw, T, K, n=None, delta=0.05, grid_size=33, payoff_upper=None):
    """Spectral-norm Lipschitz cover. Evaluate the cover using interval operations."""

    if grid_size < 2 or (grid_size - 1) & (grid_size - 2):
        raise ValueError("use a dyadic covering grid")

    def up(x):
        return np.nextafter(x, np.inf)

    def down(x):
        return np.nextafter(x, -np.inf)

    def times(x, y):
        four = np.array([x[i] * y[j] for i in (0, 1) for j in (0, 1)])
        return down(four.min(axis=0)), up(four.max(axis=0))

    def plus(x, y):
        return down(x[0] + y[0]), up(x[1] + y[1])

    def negate(x):
        return -x[1], -x[0]

    def fixed_product(bounds, w):
        lo, hi = bounds if w >= 0 else bounds[::-1]
        return down(lo * w), up(hi * w)

    def evalnet(nn, args):
        A, b, c, e = nn.par
        out = (e[0], e[0])
        for j, w in enumerate(c):
            z = (b[j], b[j])
            for i, arg in enumerate(args):
                z = plus(z, fixed_product(arg, A[i, j]))
            out = plus(
                out, fixed_product((np.maximum(0, z[0]), np.maximum(0, z[1])), w)
            )
        return out

    def spectral(nn):
        A, b, c, e = nn.par
        A = np.vectorize(F, otypes=[object])(A)
        G = A @ A.T
        if len(G) == 1:
            largest = upward(G[0, 0])
        elif len(G) == 2:
            disc = (G[0, 0] - G[1, 1]) ** 2 + 4 * G[0, 1] ** 2
            largest = (upward(G[0, 0] + G[1, 1]) + upward(disc).sqrt().next_plus()) / 2
        else:
            raise ValueError("expected one or two network inputs")
        return (largest * upward(sum(F(v) ** 2 for v in c))).sqrt().next_plus()

    with localcontext() as ctx:
        ctx.prec = 55
        ctx.rounding = ROUND_CEILING
        lip = sum(spectral(p) for p in net["phi"])
        gain = lip + 1
        for j, h in enumerate(net["h"]):
            L = spectral(h)
            radius = Decimal(1 if j == 0 else 2).sqrt().next_plus()
            center = F(h.par[3][0]) + sum(
                max(F(b), 0) * F(c) for b, c in zip(h.par[1], h.par[2])
            )
            gain += 2 * radius * L + 2 * (upward(abs(center)) + radius * L)
        points = np.linspace(-1, 1, grid_size)
        worst = -np.inf
        size = grid_size**T
        for start in range(0, size, 16384):
            idx = np.arange(start, min(size, start + 16384))
            z = points[np.asarray(np.unravel_index(idx, (grid_size,) * T))]
            total = (np.zeros(z.shape[1]), np.zeros(z.shape[1]))
            wealth = total
            for j in range(T):
                x = (z[j], z[j])
                total = plus(total, x)
                avg = (down(total[0] / (j + 1)), up(total[1] / (j + 1)))
                wealth = plus(wealth, evalnet(net["phi"][j], [x]))
                if j + 1 < T:
                    h = evalnet(net["h"][j], [x] if j == 0 else [x, avg])
                    dx = plus((z[j + 1], z[j + 1]), negate(x))
                    wealth = plus(wealth, times(h, dx))
            s = plus(avg, (-K, -K))
            # Optional one-Lipschitz payoff supplied as an outward interval upper.
            terminal = np.maximum(-s[0], s[1]) if payoff_upper is None else payoff_upper(*s)
            worst = max(worst, float(np.max(up(terminal - wealth[0]))))
        repair = max(
            Decimal(0), Decimal.from_float(float(worst)) + gain / (grid_size - 1)
        )
        stat = Decimal(0)
        if n:
            stat = (
                2 * (2 * T * upward(1 / F(delta))).ln().next_plus() / n
            ).sqrt().next_plus() * lip
        return dict(
            certified_decimal=str(upward(raw) + repair + stat),
            grid_repair=str(repair),
            statistical_margin=str(stat),
            grid_size=grid_size,
            grid_points=size,
            grid_max_upper=worst,
            lipschitz_bound=str(gain),
        )
