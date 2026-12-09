"""Create a representative solver witness, or verify it in a fresh process."""

import argparse, json, sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np
from mmot_sos.marginals import moment_pair
from mmot_sos.experiments import ROOT, exact_law_moments
from mmot_sos.sdp_builder import ChainSDP
from mmot_sos.certifier import certify, audit_violation


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--create", action="store_true")
    args = parser.parse_args()
    T, r, K = 3, 4, 0.15
    model = ChainSDP(T, r, K)
    laws, *_ = moment_pair(r, T)
    mom = [exact_law_moments(l, r) for l in laws]
    path = ROOT / "exp1/representative_witness.npz"
    if args.create:
        strategy, info = model.solve(mom)
        array = {
            f"Q_{i}_{j}": Q
            for i, qs in enumerate(strategy["Q"])
            for j, Q in enumerate(qs)
        }
        np.savez_compressed(path, w=strategy["w"], metadata=json.dumps(info), **array)
    with np.load(path, allow_pickle=False) as data:
        raw = dict(
            w=data["w"],
            Q=[
                [data[f"Q_{i}_{j}"] for j in range(len(b.grams))]
                for i, b in enumerate(model.blocks)
            ],
        )
        solver = json.loads(str(data["metadata"]))
    cert = certify(model, raw, mom, details=True)
    audit = audit_violation(cert)
    if max(audit.values()) > 1e-15 or cert["repair"] >= 1e-6:
        raise AssertionError((audit, cert["repair"]))
    result = dict(
        T=T,
        r=r,
        K=K,
        family="B+",
        moments="rational",
        solver=solver,
        repair=cert["repair"],
        local_margins=cert["block_margins"],
        block_details=cert["block_details"],
        certified_decimal=cert["objective"],
        random_points_per_check=100000,
        pgd_starts_per_check=200,
        audit=audit,
        seed=2027,
    )
    (ROOT / "exp1/witness_verification.json").write_text(
        json.dumps(result, indent=2) + "\n"
    )
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
