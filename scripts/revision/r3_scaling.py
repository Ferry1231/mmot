"""Fixed-support scaling, fresh process per cell, OS-level dense resource guards."""

from concurrent.futures import ThreadPoolExecutor, as_completed
from fractions import Fraction as F
from itertools import product
from math import comb, ceil, log2
from time import perf_counter
import json, os, resource, subprocess, sys, tempfile, ctypes
from common import OUT, fit, save
from r3_laws import mixture, moments, absolute, jensen
from mmot_sos.sdp_builder import ChainSDP
from mmot_sos.revision_models import ChainBernsteinLP
from mmot_sos.revision_witness import export_witness
from mmot_sos.marginals import Law
from mmot_sos.baselines import entropic
from mmot_sos.grid import state_grid
import numpy as np

PARTS = OUT / "r3_scaling_parts"
CHAIN = ["putinar", "schmudgen", "chain_bernstein"]
TS = (2, 4, 8, 16, 32)
RS = (2, 4, 6, 8, 10)


def reference(f, t):
    laws, b = mixture(f, t)
    if f == "S":
        unit = F(1, 2 * t * (t - 1))
        lo = sum(
            absolute(unit * sum(k * s for k, s in enumerate(signs, 1)), b)
            for signs in product([-1, 1], repeat=t - 1)
        ) / 2 ** (t - 1)
        return lo, jensen(f, t)
    # Binary transitions force history masses until the final ternary law.
    # Remaining nonzero probability is a continuous knapsack with one equality.
    paths = [([x], p) for x, p in laws[0]]
    for l in laws[1:-1]:
        paths = [
            (path + [y], p * (1 + path[-1] / y) / 2) for path, p in paths for y, _ in l
        ]
    a = laws[-1][-1][0]
    available = 1 - laws[-1][1][1]
    value = F(0)
    choices = []
    for path, w in paths:
        avg = sum(path) / t
        ratio = path[-1] / a
        left, right = abs(avg - a / t), abs(avg + a / t)
        slope = (left + right) / 2 - abs(avg)
        pmin = abs(ratio)
        value += w * (abs(avg) + ratio * (right - left) / 2 + pmin * slope)
        available -= w * pmin
        choices.append((slope, w * (1 - pmin)))
    for slope, cap in sorted(choices, reverse=True):
        add = min(available, cap)
        value += add * slope
        available -= add
    assert available == 0
    return value, value


def entropic_laws(t):
    # Symmetric three-node quantization matches true datewise E|X| exactly prior
    # to binary64 rounding. Increasing dyadic outer radii keep sums on a lattice.
    laws, b = mixture("S", t)
    sigma = F(1, 2 * (t - 1))
    unit = F(1, 2 ** ceil(log2(4 / float(min(b, sigma)))))
    a0 = round(b / unit) * unit
    step = round(sigma / unit) * unit
    out = []
    for i, law in enumerate(laws):
        a = a0 + i * step
        p = float(sum(w * absolute(x, b) for x, w in law) / a)
        assert 0 < p < 1 and a <= F(85, 100)
        out.append(
            Law(np.array([-float(a), 0.0, float(a)]), np.array([p / 2, 1 - p, p / 2]))
        )
    return out


def stamp(job):
    return PARTS / ("%s_T%d_r%d_%s.json" % job)


def witness_stats(model, raw, cert, mom, f):
    doc = export_witness(model, raw, cert, mom, [])
    doc.update(
        family=f, cone=model.cone, dense=model.dense, method=type(model).__name__
    )
    for block, b in zip(doc["blocks"], model.blocks):
        block["kind"] = b.kind
    if isinstance(model, ChainBernsteinLP):
        doc["control_degrees"] = [b.ns for b in model.blocks]
    data = json.dumps(doc, separators=(",", ":")).encode()

    def bits(o):
        if isinstance(o, dict):
            return max(map(bits, o.values()), default=0)
        if isinstance(o, (list, tuple)):
            return max(map(bits, o), default=0)
        if isinstance(o, (int, str)):
            try:
                q = F(o)
                return max(q.numerator.bit_length(), q.denominator.bit_length())
            except ValueError:
                pass
        return 0

    return len(data), bits(doc)


def size(t, r):
    q = [(comb(t, k), comb(t + r // 2 - k, t)) for k in range(min(t, r // 2) + 1)]
    g = 2 * sum(mult * d * (d + 1) // 2 for mult, d in q)
    return dict(
        gram_floats=g,
        max_psd=q[0][1],
        vars=t * (r + 1) + r + (t - 2) * comb(r + 1, 2) + g + t * r,
    )


def worker(job):
    f, t, r, m = job
    tic = perf_counter()
    if m == "dense":
        ctypes.CDLL(None).prctl(4, 0, 0, 0, 0)
        resource.setrlimit(resource.RLIMIT_AS, (8 * 1024**3,) * 2)
    try:
        if m == "structured_entropic":
            grid = state_grid(entropic_laws(t), 0, settle_affine=True)
            setup = perf_counter() - tic
            _, info = entropic(grid)
            row = dict(
                status=info["status"],
                primal_residual=info["primal_residual"],
                solve_seconds=info["wall_seconds"],
                setup_seconds=setup,
                vars=sum(map(len, grid.states[:-1])) + sum(len(l.x) for l in grid.laws),
                gram_floats=0,
                max_psd=0,
            )
        else:
            model = (
                ChainBernsteinLP(t, r)
                if m == "chain_bernstein"
                else ChainSDP(
                    t,
                    r,
                    cone="putinar" if m == "putinar" else "schmudgen",
                    dense=m == "dense",
                    tie_break=1e-5,
                )
            )
            mom = moments(f, t, r)
            setup = perf_counter() - tic
            row, raw, cert = fit(model, mom, 1, details=True)
            dims = [len(q.basis) for b in model.blocks for q in b.grams]
            row.update(
                setup_seconds=setup,
                vars=row["variables"],
                gram_floats=sum(k * (k + 1) // 2 for k in dims),
                max_psd=max(dims, default=0),
            )
            if cert and cert["status"] == "verified":
                row["witness_json_bytes"], row["max_rational_bitlen"] = witness_stats(
                    model, raw, cert, mom, f
                )
    except Exception as e:
        row = dict(
            status="memory_limit" if isinstance(e, MemoryError) else "exception",
            reason=repr(e),
        )
    row.update(
        total_seconds=perf_counter() - tic,
        peak_rss_mb=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024,
    )
    print(json.dumps(row), flush=True)


def run(job):
    f, t, r, m = job
    name = stamp(job)
    if name.exists() and (
        m != "structured_entropic"
        or json.loads(name.read_text()).get("grid_design") == "symmetric_abs_v2"
    ):
        return
    tic = perf_counter()
    peak = 0
    env = os.environ.copy()
    cmd = [sys.executable, __file__, "worker", f, str(t), str(r), m]
    import psutil

    with tempfile.TemporaryFile() as errors:
        proc = subprocess.Popen(
            cmd, stdout=subprocess.PIPE, stderr=errors, env=env, text=True
        )
        handle = psutil.Process(proc.pid)
        timeout = False
        while proc.poll() is None:
            try:
                peak = max(peak, handle.memory_info().rss / 2**20)
            except psutil.NoSuchProcess:
                pass
            if m == "dense" and perf_counter() - tic >= 120:
                proc.kill()
                timeout = True
                break
            try:
                proc.wait(timeout=0.20)
            except subprocess.TimeoutExpired:
                pass
        out, _ = proc.communicate()
        errors.seek(0)
        log = errors.read().decode(errors="replace")
    if timeout:
        row = dict(status="timeout_120s")
    elif proc.returncode or not out.strip():
        oom = any(
            s in log.lower()
            for s in ["memory allocation", "out of memory", "bad_alloc", "memoryerror"]
        )
        row = dict(
            status="memory_limit" if oom else "process_exit",
            reason=log[-600:],
            exit_code=proc.returncode,
        )
    else:
        row = json.loads(out.strip().splitlines()[-1])
    if m == "dense":
        row = size(t, r) | row
    if m == "structured_entropic":
        row["grid_design"] = "symmetric_abs_v2"
    row.update(
        family=f,
        T=t,
        r=r,
        method=m,
        peak_rss_mb=max(peak, row.get("peak_rss_mb", 0)),
        process_wall_seconds=perf_counter() - tic,
    )
    row.setdefault("total_seconds", row["process_wall_seconds"])
    tmp = name.with_suffix(".tmp")
    tmp.write_text(json.dumps(row))
    tmp.replace(name)


def main():
    PARTS.mkdir(exist_ok=True)
    fixed = [("S", t, r, m) for t, r, m in product(TS, [4, 6], CHAIN + ["dense"])] + [
        ("S", t, 0, "structured_entropic") for t in TS
    ]
    probe = list(product(["S", "H1"], [2, 4, 8], RS, CHAIN))
    jobs = list(dict.fromkeys(fixed + probe))
    jobs.sort(
        key=lambda j: (
            -(
                j[1] * j[2]
                + (180 if j[-1] == "structured_entropic" and j[1] == 32 else 0)
            )
        )
    )
    tic = perf_counter()
    with ThreadPoolExecutor(18) as ex:
        for i, done in enumerate(as_completed([ex.submit(run, j) for j in jobs]), 1):
            done.result()
            if i % 15 == 0:
                print(i, len(jobs), perf_counter() - tic, flush=True)

    def load(j):
        return json.loads(stamp(j).read_text())

    save([load(j) for j in fixed], "e4_scaling_extended.csv")
    vals = [load(j) for j in probe]
    save(vals, "e4_equal_accuracy_degrees.csv")
    out = []
    for f, t, m in product(["S", "H1"], [2, 4, 8], CHAIN):
        lo, hi = reference(f, t)
        rows = [
            row for row in vals if (row["family"], row["T"], row["method"]) == (f, t, m)
        ]
        # Any population witness tightens the common reference upper for this setting.
        hi = min(
            [hi]
            + [
                F(row["certified_decimal"])
                for row in vals
                if (row["family"], row["T"]) == (f, t) and row.get("certified_decimal")
            ]
        )
        assert lo <= hi
        for tol in (F(1, 10), F(1, 20)):
            hits = [
                row
                for row in rows
                if row.get("certified_decimal")
                and F(row["certified_decimal"]) <= lo * (1 + tol)
            ]
            best = next(iter(hits), None)
            spent = rows[: rows.index(best) + 1] if best else rows
            out.append(
                dict(
                    family=f,
                    T=t,
                    method=m,
                    epsilon_rel=float(tol),
                    ref_lower=str(lo),
                    ref_upper=str(hi),
                    r_star=best["r"] if best else None,
                    status="hit" if best else "no_certified_hit",
                    best_certified_relative_gap=min(
                        (
                            row["cert_value"] / float(lo) - 1
                            for row in rows
                            if row.get("cert_value")
                        ),
                        default=None,
                    ),
                    hit_cell_seconds=best["total_seconds"] if best else None,
                    cumulative_seconds=sum(row["total_seconds"] for row in spent),
                    peak_rss_mb=max(row["peak_rss_mb"] for row in spent),
                )
            )
    save(out, "e4_equal_accuracy.csv")
    print("wall_seconds", perf_counter() - tic, flush=True)


if __name__ == "__main__":
    if len(sys.argv) > 1:
        _, _, f, t, r, m = sys.argv
        worker((f, int(t), int(r), m))
    else:
        main()
