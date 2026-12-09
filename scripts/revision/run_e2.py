import json
"""Positive-control LP versus matched SOS at fixed data, payoff and nominal degree."""

from common import ROOT, OUT, pd, F, fit, pool, save
from instances import population, observations, get_laws
from mmot_sos.revision_witness import export_witness
from itertools import product
from time import perf_counter
from mmot_sos.revision_models import ChainBernsteinLP
from mmot_sos.sdp_builder import ChainSDP
from mmot_sos.marginals import family_a_samples, family_a_moments, sample_moments


def evaluate(job):
    case, r, n = job
    t = case["T"]
    family = case["family"]
    kind = case["kind"]
    mode = "cheb_l1_robust" if n else "exact"
    cap = 1 if kind == "straddle" else F(1, 4)
    if n:
        samples = (
            family_a_samples(t, n, 0) if family == "A" else observations(case, n, 0)
        )
        mom = sample_moments(samples, r)
    else:
        mom = family_a_moments(t, r) if family == "A" else population(case, r)
    original = case["sos_by_degree"].get(str((r, n)))
    witness = (
        {
            ("H1", 0): "witness_h1_exact.json",
            ("H1", 5000): "witness_h1_sample.json",
            ("H2a", 0): "witness_h2a_exact.json",
        }.get((family, n))
        if (t, r) == (3, 6)
        else None
    )
    if original is None or witness:
        m = ChainSDP(t, r, mode=mode, payoff=kind)
        rec, raw, certificate = fit(m, mom, cap, n or None, details=bool(witness))
        if witness:
            portable = export_witness(
                m, raw, certificate, mom, get_laws(case), samples if n else None
            )
            (OUT / witness).write_text(
                json.dumps(portable, separators=(",", ":")) + "\n"
            )
        original = dict(
            price=rec.get("cert_value"),
            time=rec["solve_seconds"],
            status=rec["status"],
            source="matched strict SOS",
        )
    rows = []
    for convention in ["theorem", "same"]:
        tic = perf_counter()
        m = ChainBernsteinLP(t, r, mode=mode, payoff=kind, convention=convention)
        setup = perf_counter() - tic
        rec, _, _ = fit(m, mom, cap, n or None)
        rows.append(
            dict(
                family=family,
                T=t,
                r=r,
                n=n,
                seed=0 if n else -1,
                mode=mode,
                method="Chain Bernstein LP",
                convention=convention,
                base_degree=m.base if convention == "theorem" else r,
                theorem_applicable=(r >= 8) if convention == "theorem" else None,
                control_net_degrees=json.dumps([b.ns for b in m.blocks]),
                setup_seconds=setup,
                ref_lower=case["ref_lower"],
                ref_upper=case["ref_upper"],
                matched_sos_value=original["price"],
                matched_sos_status=original["status"],
                matched_sos_solve_seconds=original["time"],
                matched_sos_source=original["source"],
            )
            | rec
        )
    return rows


def main():
    cases = json.loads((OUT / "e1_reference_brackets.json").read_text())
    cases = [c for c in cases if c["T"] in (3, 4)]
    e1 = pd.read_csv(OUT / "e1_hard_exact_sweep.csv", float_precision="round_trip")
    rates = pd.read_csv(ROOT / "results/exp1/rates.csv", float_precision="round_trip")
    stats = pd.read_csv(ROOT / "results/exp2/stats.csv", float_precision="round_trip")
    for t in (3, 4):
        row = rates.query("family=='A' and T==@t and K==0").iloc[0]
        cases.append(
            dict(
                family="A",
                T=t,
                kind="straddle",
                ref_lower=str(row.reference_lower),
                ref_upper=str(row.reference_upper),
            )
        )
    for c in cases:
        d = {}
        t = c["T"]
        f = c["family"]
        for r in [4, 6, 8, 10]:
            if f == "A":
                for n, part in [
                    (
                        0,
                        rates.query(
                            "family=='A' and T==@t and K==0 and r==@r and cone=='schmudgen'"
                        ),
                    ),
                    (
                        5000,
                        stats.query(
                            "T==@t and n==5000 and seed==0 and r==@r and mode=='cheb_l1_robust'"
                        ),
                    ),
                ]:
                    v = part.iloc[0]
                    d[str((r, n))] = dict(
                        price=v.cert_value,
                        time=v.wall_seconds,
                        status=v.status,
                        source="sealed Family A",
                    )
            else:
                v = e1.query(
                    "family==@f and T==@t and r==@r and method=='Chain SOS' and cone=='schmudgen' and tie_break==0"
                ).iloc[0]
                d[str((r, 0))] = dict(
                    price=v.cert_value,
                    time=v.solve_seconds,
                    status=v.status,
                    source="E1 strict SOS",
                )
        c["sos_by_degree"] = d
    jobs = list(product(cases, [10, 8, 6, 4], [0, 5000]))
    rows = []
    for group in pool(evaluate, jobs, 20):
        rows.extend(group)
        save(rows, "e2_bernstein_lp.csv")
    print("E2", len(rows), flush=True)


if __name__ == "__main__":
    main()
