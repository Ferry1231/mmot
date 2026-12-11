"""Reproduce O1 through O6, fail fast, and print the complete oral-upgrade report."""

import argparse
from pathlib import Path
import subprocess, sys, time, json, os
from campaign import OUT, ROOT, snapshot, save
from final_audit import run as audit


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--start",
        type=int,
        choices=range(1, 7),
        default=1,
        help="Resume from a completed module boundary",
    )
    parser.add_argument(
        "--fresh-checkout",
        action="store_true",
        help="Verify archived hashes, then use this checkout’s own initial mtimes for the before/after audit",
    )
    args = parser.parse_args()
    start = args.start
    if args.fresh_checkout:
        os.environ["MMOT_ORAL_FRESH_CHECKOUT"] = "1"
    snapshot()
    directory = Path(__file__).resolve().parent
    modules = {
        1: [
            ("run_o1_jackson_neumann_gate.py",),
            ("o1_exact_slack.py",),
            ("o1_norm_enclosure.py",),
            ("o1_l1_enclosures.py",),
            ("o1_tensor_pullback_check.py",),
        ],
        2: [
            ("continuous_lift.py", "huber", "8", "2"),
            ("support_grid_upper.py", "huber", "64", "128"),
            ("huber_primal_refinement.py",),
            ("run_o2_sos_vs_lp_separation.py",),
        ],
        3: [("run_o3_dual_regularity_audit.py",)],
        4: [("run_o4_chain_neural_mot.py",)],
        5: [("run_o5_scaling_and_diagnostics.py",)],
        6: [("run_o6_smile_application.py",)],
    }
    profile = []
    receipt = OUT / "campaign_timing.json"
    if start > 1 and receipt.exists():
        profile = [v for v in json.loads(receipt.read_text()) if v["module"] < start]
    for i, commands in modules.items():
        if i < start:
            continue
        for cmd in commands:
            tic = time.monotonic()
            subprocess.run(
                [sys.executable, str(directory / cmd[0]), *cmd[1:]],
                cwd=ROOT,
                check=True,
            )
            profile.append(
                dict(module=i, command=list(cmd), seconds=time.monotonic() - tic)
            )
            receipt.write_text(json.dumps(profile, indent=2))
    replay = subprocess.check_output(
        [
            sys.executable,
            "-S",
            str(directory / "replay_smile.py"),
            str(OUT / "witness_smile_sample.json"),
        ],
        text=True,
    )
    (OUT / "o6_replay.json").write_text(replay)
    test = subprocess.check_output(
        [sys.executable, "-m", "pytest", "-q"], cwd=ROOT, text=True
    )
    (OUT / "pytest.md").write_text("```text\n" + test.strip() + "\n```\n")
    save(
        [
            {
                "module": f"O{i}",
                "wall_seconds": round(
                    sum(r["seconds"] for r in profile if r["module"] == i), 3
                ),
            }
            for i in sorted({r["module"] for r in profile})
        ],
        "wall_clock.csv",
    )
    audit()
    subprocess.run([sys.executable, str(directory / "report.py")], check=True, cwd=ROOT)


if __name__ == "__main__":
    main()
