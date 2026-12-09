"""Attach rigorous price intervals and fine-lattice estimates to experimental rows."""

import sys, os
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np
import pandas as pd
from mmot_sos.experiments import ROOT
from mmot_sos.marginals import moment_pair, component_asian
from fractions import Fraction as F


def read(path):
    return pd.read_csv(
        path,
        float_precision="round_trip",
        dtype={"certified_decimal": str, "exact_lower": str, "exact_upper": str},
    )


def save(frame, path):
    tmp = path.with_suffix(".updated")
    frame.to_csv(tmp, index=False)
    os.replace(tmp, path)


def update_reference():
    folder = ROOT / "exp1"
    refs = read(folder / "references.csv")
    fine = (
        read(folder / "grid_refinement.csv")
        .query("status=='optimal'")
        .sort_values("subdiv")
        .groupby(["T", "K"])
        .tail(1)
    )
    intervals = read(folder / "continuous_brackets.csv").set_index(["T", "K"])
    rows = []
    for old in refs.to_dict("records"):
        t, k = old["T"], old["K"]
        if old["family"] == "A":
            raw = fine[(fine["T"] == t) & (fine.K == k)].iloc[0].to_dict()
            box = intervals.loc[t, k]
            estimate = np.clip(raw["value"], box.lower, box.upper)
            rows.append(
                old
                | raw
                | dict(
                    value=estimate,
                    grid_value=raw["value"],
                    lower=box.lower,
                    upper=box.upper,
                    exact_lower=box.exact_lower,
                    exact_upper=box.exact_upper,
                    bracket="rational continuous martingale lower witness / Jensen upper bound",
                )
            )
        else:
            a, b, *_ = moment_pair(old["r"], t)
            sol = component_asian(a if old["family"] == "B+" else b, k)
            rows.append(
                old
                | sol
                | dict(
                    lower=np.nextafter(float(F(sol["exact_lower"])), -np.inf),
                    upper=np.nextafter(float(F(sol["exact_upper"])), np.inf),
                    bracket="verified rational primal/dual witnesses",
                )
            )
    d = pd.DataFrame(rows)
    save(d, folder / "references.csv")
    return d


def attach(path, refs):
    d = read(path)
    is_rates = "cone" in d
    from mmot_sos.certifier import upper_float

    if "certified_decimal" in d:
        d["cert_value"] = [
            upper_float(F(x)) if pd.notna(x) else np.nan for x in d.certified_decimal
        ]
    refs = refs.rename(
        columns={"value": "comp_value", "lower": "comp_lower", "upper": "comp_upper"}
    )
    refcols = ["comp_value", "comp_lower", "comp_upper"]
    keys = ["T", "K", "r", "family"] if is_rates else ["T"]
    if is_rates:
        A = refs[refs.family == "A"].drop(columns="r")
        parts = [
            d[d.family == "A"].merge(
                A[["T", "K", "family"] + refcols],
                on=["T", "K", "family"],
                validate="many_to_one",
            ),
            d[d.family != "A"].merge(
                refs[keys + refcols], on=keys, validate="many_to_one"
            ),
        ]
        d = pd.concat(parts, ignore_index=True)
    else:
        d = d.merge(
            refs.query("family=='A' and K==0")[["T"] + refcols],
            on="T",
            validate="many_to_one",
        )
    d["reference"] = d.pop("comp_value")
    d["reference_lower"] = d.pop("comp_lower")
    d["reference_upper"] = d.pop("comp_upper")
    prefix = "poc" if "poc" in d else "excess"
    d[prefix] = d.cert_value - d.reference
    d[prefix + "_lower"] = d.cert_value - d.reference_upper
    d[prefix + "_upper"] = d.cert_value - d.reference_lower
    if "coverage" in d:
        d["coverage"] = (d.cert_value >= d.reference).astype(int)
        d["coverage_lower"] = (d.cert_value >= d.reference_upper).astype(int)
        d["coverage_upper"] = (d.cert_value >= d.reference_lower).astype(int)
    save(d, path)
