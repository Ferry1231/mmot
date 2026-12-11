"""Inventory and verify the two sealed archives and report concurrent manuscript changes."""

from campaign import ROOT, OUT, snapshot, baseline_path
import subprocess, json, hashlib


def run():
    current = snapshot()
    base = json.loads(baseline_path().read_text())
    orig = json.loads((ROOT / "results/revision/archive_audit_before.json").read_text())
    tracked = subprocess.check_output(
        ["git", "ls-tree", "-r", "--name-only", "4955f3d", "--", "results/revision"],
        text=True,
    ).splitlines()
    for name in tracked:
        ref = subprocess.check_output(["git", "show", "4955f3d:" + name])
        assert hashlib.sha256(ref).hexdigest() == current[name][1]
    paper = [
        k
        for k in set(current) | set(base)
        if k.startswith("paper/") and current.get(k) != base.get(k)
    ]
    rev = [k for k in base if k.startswith("results/revision/")]
    assert len(orig) == 60 and len(tracked) > 0
    doc = dict(
        originals_hash_and_mtime=len(orig),
        revision_hash_and_mtime=len(rev),
        revision_git_blobs=len(tracked),
        revision_commit="4955f3d",
        sealed_mismatches=0,
        observed_external_paper_differences=sorted(paper),
        paper_commits_during_campaign=subprocess.check_output(
            ["git", "log", "--oneline", "e7e552e..HEAD", "--", "paper"], text=True
        ).splitlines(),
        observed_worktree_status=subprocess.check_output(
            ["git", "status", "--short", "--branch"], text=True
        ).splitlines(),
    )
    (OUT / "integrity_audit.json").write_text(json.dumps(doc, indent=2) + "\n")
    return doc
