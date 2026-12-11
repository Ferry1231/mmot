from campaign import OUT, F, np, pd, save, parallel
from bench import payoff, laws, population, model
from common import fit
from math import comb
from mmot_sos.marginals import rational_path_bracket
from time import perf_counter


# Rational path simplex for payoffs depending on the terminal coordinate as well as average.
def truth(f, t, kind, martingale=True, neg=False):
    l = laws(f, t)
    if kind != "cubic":
        return rational_path_bracket(
            l, 0, lambda s: (-1 if neg else 1) * payoff(kind, 0, s, t), martingale
        )
    # The cubic also depends on the final coordinate, so retain the full path.
    from sparse_truth import path_lp

    return path_lp(
        l,
        lambda xs: (-1 if neg else 1) * payoff(kind, xs[-1], sum(xs) / t, t),
        martingale,
    )


def smoothed_huber(s):
    # E Huber(s+U) via its two quadratic hinges and exact Beta integrals.
    b = F(1, 25)
    tau = F(3, 20)

    def hinge2(k):
        z = max(F(0), min(F(1), (k - s + b) / (2 * b)))
        h = s - b - k
        return sum(
            630
            * (-1) ** i
            * comb(4, i)
            * comb(2, j)
            * h ** (2 - j)
            * (2 * b) ** j
            * (1 - z ** (5 + i + j))
            / (5 + i + j)
            for i in range(5)
            for j in range(3)
        )

    return -s - tau / 2 + (hinge2(-tau) - hinge2(tau)) / (2 * tau)


def screen():
    rows = []
    for f, kind in [
        ("H1", "huber"),
        ("H1-cont", "huber"),
        ("H1", "quartic"),
        ("H2a", "quartic"),
        ("H1", "inverted"),
        ("H2a", "inverted"),
        ("asym", "cubic"),
        ("asym_skew", "cubic"),
    ]:
        for t in [2, 3] if f.startswith("asym") else [3, 4]:
            if f == "H1-cont":
                low, _ = rational_path_bracket(laws(f, t), 0, smoothed_huber)
                static, _ = rational_path_bracket(laws(f, t), 0, smoothed_huber, False)
                # Share an independent Beta shift along each atomic path. Both
                # the static law and the generating martingale retain the target marginals.
                upper = (
                    sum(
                        w * smoothed_huber(x)
                        for l in laws(f, t)
                        for x, w in zip(l.exact_x, l.exact_p)
                    )
                    / t
                )
                negative, _ = rational_path_bracket(
                    laws(f, t), 0, lambda s: -smoothed_huber(s)
                )
                nonunique = low + negative > 0
            else:
                low, upper = truth(f, t, kind)
                static, _ = truth(f, t, kind, False)
                nlow, _ = truth(f, t, kind, True, True)
                nonunique = low + nlow > 0
            radius = max(max(map(abs, l.exact_x)) for l in laws(f, t)) + (
                F(1, 25) if f == "H1-cont" else 0
            )
            gap = (static - upper) / abs(upper) if upper else 0
            rows.append(
                dict(
                    family=f,
                    T=t,
                    payoff=kind,
                    lower=str(low),
                    upper=str(upper),
                    static_lower=str(static),
                    gap=float(gap),
                    relative_width=float((upper - low) / abs(low)),
                    support=float(radius),
                    nonunique=nonunique,
                    passed=radius < F(9, 10)
                    and nonunique
                    and gap >= F(15, 100)
                    and upper - low < abs(low) / 500,
                )
            )
    return rows


def single(job):
    f, t, r, kind, method, w = job
    tic = perf_counter()
    m = model(t, r, kind, method, weight=w)
    setup = perf_counter() - tic
    row, _, _ = fit(m, population(f, t, r), 1)
    return dict(
        family=f,
        T=t,
        r=r,
        payoff=kind,
        method=method,
        tie_break=w,
        setup_seconds=setup,
        **row,
    )


def toy_rows():
    # A T=2 cash-only terminal hedge with claim -x_2². In z=(x_2+1)/2
    # its local residual is (2z-1)²+c. The other block is identically zero.
    rows = []
    for r in [4, 8, 12, 16, 24, 32, 48, 64]:
        net = [F(1) - 4 * F(i, r) + 4 * F(comb(i, 2), comb(r, 2)) for i in range(r + 1)]
        price = max(F(0), -min(net))
        assert price == F(1, r - 1) and net[r // 2] == -price
        rows.append(
            dict(
                r=r,
                sos_gap="0",
                bernstein_gap=str(price),
                minimum_control_index=net.index(min(net)),
                r_times_gap=float(r * price),
                contact_x=0,
                hedge_class="terminal cash shift of fixed quadratic residual",
            )
        )
    return rows


def main():
    screenrows = screen()
    save(screenrows, "o2_screening.csv")
    jobs = [
        (c["family"], c["T"], r, c["payoff"], method, w)
        for c in screenrows
        for r in ([2, 4, 6, 8, 10, 12] if c["T"] == 3 else [2, 4, 6, 8, 10])
        for method in ["schmudgen", "putinar", "lp0", "lp2", "lp4", "static"]
        for w in ([0, 1e-5] if method in ["schmudgen", "putinar"] else [0])
    ]
    # Preserve all screen failures, including exploratory sweeps on non-passing instances.
    partial = OUT / "o2_separation_sweep.csv"
    rows = (
        pd.read_csv(partial, dtype={"certified_decimal": str}).to_dict("records")
        if partial.exists()
        else []
    )
    known = {
        (x["family"], x["T"], x["r"], x["payoff"], x["method"], x["tie_break"])
        for x in rows
    }
    jobs = sorted((j for j in jobs if j not in known), key=lambda v: -v[2])
    for row in parallel(single, jobs, 32):
        rows.append(row)
        if len(rows) % 10 == 0:
            save(rows, partial.name)
    save(rows, partial.name)
    for c in screenrows:
        if c["family"] == "H1-cont":
            for path in sorted(OUT.glob("continuous_lift_huber*.csv")):
                df = pd.read_csv(path, dtype=str)
                group = df[df["T"] == str(c["T"])]
                if len(group):
                    low = sum(F(a) * F(b) for a, b in zip(group.weight, group.lower))
                    rounded = F((low * 10**20).__floor__(), 10**20)
                    c["lower"] = str(max(F(c["lower"]), rounded))
            high = min(
                F(row["certified_decimal"])
                for row in rows
                if row["family"] == c["family"]
                and row["T"] == c["T"]
                and row.get("certified_decimal")
            )
            c["best_sos_upper"] = str(high)
            for path in OUT.glob("support_grid_upper_huber*.csv"):
                q = pd.read_csv(path, dtype=str)
                high = min(
                    [high] + [F(v) for v in q.loc[q["T"] == str(c["T"]), "upper"]]
                )
            c["upper"] = str(high)
            c["relative_width"] = float(high / F(c["lower"]) - 1)
            c["gap"] = float(F(c["static_lower"]) / high - 1)
            c["passed"] = (
                c["relative_width"] < 0.002
                and c["gap"] >= 0.15
                and c["nonunique"]
                and c["support"] < 0.90
            )
    save(screenrows, "o2_screening.csv")
    save(toy_rows(), "o2_toy_saturation_witness.csv")
    rates = []
    for keys, g in pd.DataFrame(rows).groupby(
        ["family", "T", "payoff", "method", "tie_break"]
    ):
        ref = next(
            c for c in screenrows if (c["family"], c["T"], c["payoff"]) == keys[:3]
        )
        excess = g.cert_value - float(F(ref["lower"]))
        ok = excess > 1e-12
        rates.append(
            dict(zip(["family", "T", "payoff", "method", "tie_break"], keys))
            | dict(
                eta=-np.polyfit(np.log(g.r[ok]), np.log(excess[ok]), 1)[0]
                if ok.sum() > 1
                else None,
                exact_below_1e7_at_r6=bool((excess[g.r <= 6] < 1e-7).any()),
                screen_pass=ref["passed"],
                **{
                    f"r_at_{p}pct": g.r[
                        excess <= float(F(ref["lower"])) * p / 100
                    ].min()
                    for p in [1, 2, 5]
                },
            )
        )
    df = pd.DataFrame(rates)
    for p in (1, 2, 5):
        col = f"r_at_{p}pct"
        best = (
            df[df.method.isin(["schmudgen", "putinar"])]
            .groupby(["family", "T", "payoff"])[col]
            .min()
            .rename("best")
        )
        df[f"degree_over_best_sos_{p}pct"] = (
            df[col] / df.join(best, on=["family", "T", "payoff"]).best
        )
    save(df, "o2_separation_rates.csv")


if __name__ == "__main__":
    main()
