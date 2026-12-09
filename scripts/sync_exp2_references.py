"""Synchronize statistical comparisons from Exp 1 without solving an SDP."""

from pathlib import Path
import shutil
import numpy as np
from reference_tables import ROOT, read, save

COLS = ["reference", "reference_lower", "reference_upper"]


def sync(path=None):
    path = Path(path) if path else ROOT / "exp2/stats.csv"
    old = read(path)
    canonical = (
        read(ROOT / "exp1/rates.csv")
        .query("family=='A' and K==0")[["T", *COLS]]
        .drop_duplicates()
    )
    if not canonical["T"].is_unique:
        raise ValueError("Conflicting reference brackets in Exp 1")
    refs = canonical.set_index("T")
    d = old.copy()
    for col in COLS:
        d[col] = d["T"].map(refs[col])
    assert d[COLS].notna().all().all()
    for suffix, ref in [
        ("", "reference"),
        ("_lower", "reference_upper"),
        ("_upper", "reference_lower"),
    ]:
        d["excess" + suffix] = d.cert_value - d[ref]
        d["coverage" + suffix] = (d.cert_value >= d[ref]).astype(int)
    assert d.groupby("T")[COLS].nunique().eq(1).all().all()
    assert np.array_equal(d.cert_value, old.cert_value, equal_nan=True)
    if not path.with_suffix(".csv.bak").exists():
        shutil.copy2(path, path.with_suffix(".csv.bak"))
    save(d, path)
    check = read(path)
    assert check.groupby("T")[COLS].nunique().eq(1).all().all()
    print(check[["T", *COLS]].drop_duplicates().to_string(index=False))
    return check


def paired_counts(d):
    keys = ["T", "r", "n", "seed", "mode"]
    assert not d.duplicated(keys).any()
    modes = {"empirical_unreg", "cheb_l1_robust", "lipschitz_w1", "sample_split"}
    groups = d.groupby(keys[:-1])["mode"].agg(set)
    if len(groups) != 1200 or not groups.map(lambda s: s == modes).all():
        raise ValueError("Missing a seed or one of its four estimators")
    paired = groups.reset_index().groupby(["T", "r", "n"]).seed.agg(set)
    assert len(paired) == 40 and paired.map(lambda s: s == set(range(30))).all()
    target = groups.loc[(3, 12)]
    for n in [200, 1000, 5000, 20000]:
        for seed in [16, 17]:
            assert target.loc[(n, seed)] == modes
    return len(groups)


if __name__ == "__main__":
    data = sync()
    if len(data) == 4800:
        print("Complete four-mode seed groups", paired_counts(data))
