"""Portable rational witnesses. The replay program independently rebuilds all polynomials."""

import hashlib, json
from fractions import Fraction as F


def export_witness(model, raw, cert, moments, laws, samples=None):
    fields = {
        f"{k}{t}": [str(F(raw["w"][i])) for i in ids]
        for (k, t), (ids, _) in model.fields.items()
    }
    blocks = []
    for b, qs, ledger in zip(model.blocks, raw["Q"], cert["block_details"]):
        segment = model.branches.get(b.kind)
        grams = [
            dict(
                subset=list(g.subset),
                Q=[[str(F(v)) for v in row] for row in q],
                tau=l["tau_exact"],
            )
            for g, q, l in zip(b.grams, qs, ledger["grams"])
        ]
        blocks.append(
            dict(
                t=b.t, segment=list(map(str, segment)) if segment else None, grams=grams
            )
        )
    doc = dict(
        T=model.T,
        r=model.r,
        K=str(model.K),
        payoff=model.payoff,
        fields=fields,
        blocks=blocks,
        actual={
            str(a["date"]): a["actual"]
            for a in cert["repair_ledger"]
            if a["field"] == "phi"
        },
        moments=[list(map(str, row)) for row in moments],
        laws=[
            dict(x=list(map(str, l.exact_x)), p=list(map(str, l.exact_p))) for l in laws
        ],
        objective=cert["objective"],
        delta="1/20",
    )
    if samples is not None:
        doc["samples"] = [[float(x).hex() for x in row] for row in samples]
        doc["samples_sha256"] = hashlib.sha256(
            json.dumps(doc["samples"], separators=(",", ":")).encode()
        ).hexdigest()
    return doc
