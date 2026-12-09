import json
from common import OUT, fit, cap_fields, pool, save, F
from instances import CANDIDATES, screen, population
from itertools import product
from time import perf_counter
from mmot_sos.sdp_builder import ChainSDP
from mmot_sos.revision_models import MomentStaticSOS
from mmot_sos.certifier import upward


def evaluate(job):
    case, r, method, cone, weight = job
    kind = case["kind"]
    cap = 1 if kind == "straddle" else F(1, 4)
    tic = perf_counter()
    cls = MomentStaticSOS if method == "Univariate static SOS" else ChainSDP
    model = cls(
        case["T"],
        r,
        0,
        cone=cone,
        tie_break=weight,
        payoff=kind,
        static_only=method == "Static-only chain SOS",
    )
    setup = perf_counter() - tic
    rec, _, _ = fit(
        model,
        population(case, r),
        cap,
        timeout=max(1, 290 - setup) if r == 12 else None,
    )
    return (
        dict(
            family=case["family"],
            T=case["T"],
            r=r,
            method=method,
            cone=cone,
            tie_break=weight,
            setup_seconds=setup,
            ref_lower=case["ref_lower"],
            ref_upper=case["ref_upper"],
            candidate=case["index"],
        )
        | rec
    )


def main():
    start = perf_counter()
    screened = [row for batch in pool(screen, list(CANDIDATES), 7) for row in batch]
    selected = []
    for key in CANDIDATES:
        hits = [d for d in screened if (d["family"], d["T"]) == key and d["passed"]]
        if hits:
            selected.append(hits[0])
    for row in screened:
        row["selected"] = row in selected
    save(screened, "e1_instance_screening.csv")
    (OUT / "e1_reference_brackets.json").write_text(json.dumps(selected, indent=2))
    if len(selected) != len(CANDIDATES):
        raise RuntimeError(
            "Missing screened family/horizon. See complete screening CSV before any SOS fit."
        )
    print(
        "Screening passed",
        [(v["family"], v["T"], v["index"], v["static_gap"]) for v in selected],
        flush=True,
    )
    rows = []
    jobs = []
    for c in selected:
        cap = 1 if c["family"] == "H1" else F(1, 4)
        for name, val in [
            ("Trivial cap", F(cap)),
            ("Exact Jensen", F(c["jensen"]) if c["jensen"] else None),
        ]:
            if val is not None:
                rows.append(
                    dict(
                        family=c["family"],
                        T=c["T"],
                        r=0,
                        method=name,
                        ref_lower=c["ref_lower"],
                        ref_upper=c["ref_upper"],
                        status="analytic",
                    )
                    | cap_fields(upward(val), cap)
                )
        for r in [4, 6, 8, 10, 12] if c["T"] == 3 else [4, 6, 8, 10]:
            jobs.extend(
                (c, r, "Chain SOS", cone, w)
                for cone, w in product(["schmudgen", "putinar"], [0, 1e-5])
            )
            jobs.append((c, r, "Static-only chain SOS", "schmudgen", 0))
            if c["family"] == "H1":
                jobs.append((c, r, "Univariate static SOS", "schmudgen", 0))
    # Begin the larger feasible fits early. All candidates were screened before this point.
    jobs.sort(key=lambda j: (-j[1], -j[0]["T"]))
    for row in pool(evaluate, jobs, 32):
        rows.append(row)
        if len(rows) % 10 == 0:
            save(rows, "e1_hard_exact_sweep.csv")
    save(rows, "e1_hard_exact_sweep.csv")
    print("E1", len(rows), perf_counter() - start, flush=True)


if __name__ == "__main__":
    main()
