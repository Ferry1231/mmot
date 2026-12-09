"""Horizon sweep with isolated, resource-limited dense solves."""

import sys, os, itertools, multiprocessing as mp, resource
from pathlib import Path
from math import comb

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from time import perf_counter
import numpy as np
from mmot_sos.experiments import ROOT, run_jobs, solve_cell
from mmot_sos.sdp_builder import ChainSDP
from mmot_sos.marginals import family_a_moments
from mmot_sos.baselines import entropic, fitted_grid
from mmot_sos.grid import state_grid


CHAIN = {"Chain SOS (Schmudgen)": "schmudgen", "Chain SOS (Putinar)": "putinar"}
METHODS = ["Dense SOS", *CHAIN, "Structured entropic"]
TIE_BREAK = 1e-4


def dense_size(T, r):
    qs = [(comb(T, k), comb(T + r // 2 - k, T)) for k in range(min(T, r // 2) + 1)]
    gram = 2 * sum(n * q * (q + 1) // 2 for n, q in qs)
    fields = T * (r + 1) + r + (T - 2) * comb(r + 1, 2)
    return dict(
        gram_floats=gram,
        max_psd=qs[0][1],
        certificate_floats=fields + gram,
        variables=fields + gram + T * r,
    )


def dense_run(pipe, T, r, log_path):
    # Bound memory in this child only. Include construction in the deadline.
    if sys.platform.startswith("linux"):
        # Skip the host crash reporter when a memory-limited allocator aborts.
        # Piped core_dump handlers can ignore RLIMIT_CORE.
        import ctypes

        if ctypes.CDLL(None, use_errno=True).prctl(4, 0, 0, 0, 0) != 0:
            raise OSError(ctypes.get_errno(), "PR_SET_DUMPABLE failed")
    with open(log_path, "w") as log:
        os.dup2(log.fileno(), 2)
    limit = 8 * 1024**3
    resource.setrlimit(resource.RLIMIT_AS, (limit, limit))
    try:
        tic = perf_counter()
        model = ChainSDP(T, r, dense=True, tie_break=TIE_BREAK)
        build = perf_counter() - tic
        _, info = solve_cell(model, family_a_moments(T, r), trace=True)
        pipe.send(info | dict(build_seconds=build))
    except Exception as exc:
        pipe.send(
            dict(
                status="memory_limit"
                if isinstance(exc, MemoryError)
                else "dense_solver_error",
                error=repr(exc),
            )
        )
    finally:
        pipe.close()


def cell(T, r, method):
    tic = perf_counter()
    if method == "Dense SOS":
        shape = dense_size(T, r)
        ctx = mp.get_context("spawn")
        recv, send = ctx.Pipe(duplex=False)
        log_path = ROOT / f"exp4/dense_logs/T{T}_r{r}.log"
        log_path.parent.mkdir(parents=True, exist_ok=True)
        proc = ctx.Process(target=dense_run, args=(send, T, r, log_path))
        proc.start()
        send.close()
        if recv.poll(120):
            try:
                info = recv.recv()
            except EOFError:
                proc.join()
                diagnostic = (
                    log_path.read_text(errors="replace") if log_path.exists() else ""
                )
                oom = any(
                    word in diagnostic.lower()
                    for word in [
                        "memory allocation of",
                        "out of memory",
                        "std::bad_alloc",
                        "memoryerror",
                    ]
                )
                info = dict(
                    status="memory_limit" if oom else "process_exit",
                    exit_code=proc.exitcode,
                )
            proc.join()
        else:
            proc.terminate()
            proc.join(1)
            if proc.is_alive():
                proc.kill()
                proc.join(1)
            info = dict(status="timeout_120s")
        recv.close()
        info = shape | info | dict(diagnostic_log=str(log_path.relative_to(ROOT)))
    elif method in CHAIN:
        model = ChainSDP(T, r, cone=CHAIN[method], tie_break=TIE_BREAK)
        build = perf_counter() - tic
        _, info = solve_cell(model, family_a_moments(T, r), trace=True)
        info["build_seconds"] = build
        info["temporal_schur_bandwidth"] = model.schur_bandwidth()
    else:
        g = state_grid(fitted_grid(T, stride=4), 0)
        build = perf_counter() - tic
        _, info = entropic(g)
        info["build_seconds"] = build
        info.update(
            variables=sum(len(z) for z in g.states[:-1])
            + sum(len(l.x) for l in g.laws),
            gram_floats=0,
            max_psd=0,
            verify_seconds=np.nan,
        )
    info.setdefault("certificate_floats", 0)
    info["tie_break"] = TIE_BREAK if method != "Structured entropic" else None
    info["cone"] = CHAIN.get(method, "schmudgen" if method == "Dense SOS" else None)
    info["end_to_end_seconds"] = perf_counter() - tic
    info.setdefault("wall_seconds", info["end_to_end_seconds"])
    info.setdefault(
        "iteration_seconds",
        info.get("solver_seconds", info["wall_seconds"])
        / max(1, info.get("iterations") or 1),
    )
    if not info.get("iterations"):
        info["iteration_seconds"] = np.nan
    info["sec_per_iter"] = info["iteration_seconds"]
    info["total_repair"] = info.get("repair", np.nan)
    if method == "Structured entropic":
        info["solver_seconds"] = info["wall_seconds"]
    return info


def main():
    run_jobs(
        cell,
        itertools.product(
            [2, 3, 4, 6, 8, 12, 16],
            [4, 6],
            METHODS,
        ),
        ROOT / "exp4/scaling.csv",
        ["T", "r", "method"],
        int(os.getenv("MMOT_WORKERS", "8")),
    )


if __name__ == "__main__":
    main()
