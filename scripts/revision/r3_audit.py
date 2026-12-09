"""Read-only archive check and paired E1 tie-break audit."""

import hashlib
import json

from common import OUT, ROOT, pd, save


def archive():
    manifest = json.loads((OUT / "archive_audit_before.json").read_text())
    assert len(manifest) == 60
    for name, (mtime, digest) in manifest.items():
        p = ROOT / name
        assert (
            p.stat().st_mtime_ns == mtime
            and hashlib.sha256(p.read_bytes()).hexdigest() == digest
        ), name
    return len(manifest)


def main():
    archive()
    d = pd.read_csv(OUT / "e1_hard_exact_sweep.csv").query("method=='Chain SOS'")
    keys = ["family", "T", "r", "cone"]
    base = d.query("tie_break==0")[keys + ["cert_value"]].rename(
        columns={"cert_value": "base"}
    )
    pairs = d.merge(base, on=keys, validate="many_to_one")
    rows = []
    for (family, lam), g in pairs.groupby(["family", "tie_break"]):
        change = g.cert_value - g.base
        rows.append(
            dict(
                family=family,
                tie_break=lam,
                optimal=g.status.eq("optimal").sum(),
                total=len(g),
                verified_pairs=change.count(),
                max_repair=g.repair.max(),
                max_static_l1=g.static_l1_norm.max(),
                max_abs_price_shift=change.abs().max(),
                max_price_increase=change.max(),
            )
        )
    save(rows, "e1_tiebreak_check.csv")


if __name__ == "__main__":
    main()
