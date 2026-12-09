"""Combine two independently valid population uppers, log the generative lower."""

from r3_laws import mixture, absolute
from common import OUT, F, pd, save
from itertools import product
import json


def main():
    path = OUT / "e1_h1_cont_references.json"
    refs = json.loads(path.read_text())
    table = pd.read_csv(
        OUT / "e1_h1_cont_check.csv",
        dtype={"certified_decimal": str},
        float_precision="round_trip",
    )
    for row in refs:
        t = row["T"]
        laws, b = mixture("H1-cont", t)
        explicit = F(0)
        for sequence in product(*([x for x, _ in l] for l in laws)):
            w = F(1, 2)
            for x, y, nxt in zip(sequence, sequence[1:], laws[1:]):
                p = 2 * nxt[-1][1]
                w *= 1 - p if y == 0 else (p + x / y) / 2
            explicit += w * absolute(sum(sequence) / t, b)
        best = (
            table[(table["T"] == t) & (table.method == "chain_sos")]
            .sort_values("cert_value")
            .iloc[0]
        )
        u1 = F(row.get("refined_spline_upper", row["ref_upper"]))
        u2 = F(best.certified_decimal)
        upper = min(u1, u2)
        lower = F(row["ref_lower"])
        assert explicit <= lower <= upper <= u1
        row.update(
            explicit_generating_price=str(explicit),
            refined_spline_upper=str(u1),
            sos_upper_degree=int(best.r),
            sos_upper_exact=str(u2),
            ref_upper=str(upper),
            relative_width=float(upper / lower - 1),
            jensen_gap=float(F(row["jensen"]) / upper - 1),
            static_gap=float(F(row["static_feasible_lower"]) / upper - 1),
        )
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(refs, indent=2))
    tmp.replace(path)
    table = table.drop(columns=[k for k in refs[0] if k != "T" and k in table])
    save(
        table.merge(pd.DataFrame(refs), on="T", validate="many_to_one"),
        "e1_h1_cont_check.csv",
    )


if __name__ == "__main__":
    main()
