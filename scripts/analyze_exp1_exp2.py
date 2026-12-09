"""Read immutable experimental checkpoints and report the deduplicated design."""

from datetime import datetime, timezone
from itertools import product
from pathlib import Path
import os
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "results"
GROUP = ["T", "r", "n", "mode"]
KEY = GROUP + ["seed"]
MODES = ["empirical_unreg", "cheb_l1_robust", "lipschitz_w1", "sample_split"]
DEGREES = [4, 6, 8, 10, 12]
SIZES = [200, 1000, 5000, 20000]


def table(frame):
    def fmt(x):
        if pd.isna(x):
            return "—"
        if isinstance(x, (float, np.floating)):
            return f"{x:.6g}"
        return str(x)

    return "\n".join(
        [
            "| " + " | ".join(frame.columns) + " |",
            "|" + "---|" * len(frame.columns),
            *[
                "| " + " | ".join(map(fmt, row)) + " |"
                for row in frame.itertuples(index=False, name=None)
            ],
        ]
    )


def worker_count():
    # A pool worker inherits its parent's log file and Python command.
    workers = 0
    for proc in Path("/proc").glob("[0-9]*"):
        try:
            log = os.readlink(proc / "fd/1")
            if not (Path(log).name.startswith("mmot-exp2") and log.endswith(".log")):
                continue
            ppid = int((proc / "stat").read_text().rsplit(")", 1)[1].split()[1])
            if (proc / "comm").read_text().startswith("python") and (
                Path(f"/proc/{ppid}/comm").read_text().startswith("python")
            ):
                workers += 1
        except (FileNotFoundError, PermissionError, ProcessLookupError):
            pass
    return workers


def snapshot():
    frames = []
    for p in sorted(
        (RES / "exp2").glob("*.csv"), key=lambda p: (p.name != "stats.csv", p.name)
    ):
        columns = pd.read_csv(p, nrows=0).columns
        if not set(KEY + ["status", "cert_value", "raw_value"]) <= set(columns):
            continue
        frames.append(pd.read_csv(p, float_precision="round_trip"))
    d = pd.concat(frames, ignore_index=True)
    finite = d.status.isin(["optimal", "optimal_inaccurate"]) & np.isfinite(
        d.cert_value
    )
    unbounded = (
        d["mode"].eq("empirical_unreg")
        & d.status.eq("unbounded")
        & np.isneginf(d.raw_value)
    )
    return d[finite | unbounded].drop_duplicates(KEY).copy()


def main():
    rates = pd.read_csv(RES / "exp1/rates.csv", float_precision="round_trip")
    d = snapshot()
    refs = rates.query("family=='A' and K==0").drop_duplicates("T").set_index("T")
    d["excess"] = d.cert_value - d["T"].map(refs.reference)
    d["cov"] = d.cert_value >= d["T"].map(refs.reference)
    d["cov_upper"] = d.cert_value >= d["T"].map(refs.reference_upper)
    groups = d.groupby(GROUP)
    design = list(product([3, 4], DEGREES, SIZES, MODES))
    missing = []
    rows = []
    for key in design:
        g = groups.get_group(key) if key in groups.groups else d.iloc[:0]
        omitted = sorted(set(range(30)) - set(g.seed))
        if omitted:
            missing.append(
                dict(zip(GROUP, key)) | dict(missing_seeds=",".join(map(str, omitted)))
            )
        rows.append(
            dict(zip(GROUP, key))
            | dict(
                n_completed=len(g),
                pct_optimal=100 * g.status.eq("optimal").mean(),
                pct_unbounded=100 * g.status.eq("unbounded").mean(),
                coverage_vs_ref=g["cov"].mean(),
                coverage_vs_ref_upper=g.cov_upper.mean(),
                mean_excess=g.excess.mean(),
                median_excess=g.excess.dropna().median(),
                q05_excess=g.excess.quantile(0.05),
                q95_excess=g.excess.quantile(0.95),
                mean_l1=g.l1.mean(),
                mean_derivative_norm=g.derivative_norm.mean(),
                mean_repair=g.repair.mean(),
                median_solver_seconds=g.solver_seconds.dropna().median(),
            )
        )
    core = pd.DataFrame(rows)
    workers = worker_count()
    timing = []
    loads = []
    for (t, r), g in core.groupby(["T", "r"]):
        if g.n_completed.sum() == 480:
            continue
        study = d[(d["T"] == t) & (d.r == r)]
        seconds = study.wall_seconds.dropna().median()
        nf = int((30 - g.loc[g["mode"] != "empirical_unreg", "n_completed"]).sum())
        na = int((30 - g.loc[g["mode"] == "empirical_unreg", "n_completed"]).sum())
        timing.append(
            dict(
                T=t,
                r=r,
                missing_SDP=nf,
                missing_analytic=na,
                median_wall_seconds=seconds,
            )
        )
        loads.extend([seconds] * nf)
    eta = (
        (max(sum(loads) / max(workers, 1), max(loads, default=0)) / 60)
        if workers or not loads
        else np.inf
    )
    lines = [
        "# 实验 1 与实验 2 中期诊断",
        "",
        datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "",
        "## 实验 2 进度与尾部决策",
        "",
        f"已完成 **{len(d):,} / 4,800** 个唯一配置，缺 {4800 - len(d)} 个。检测到 {workers} 个实验 2 工作进程。按剩余单元的已完成 SDP 时长中位数估算，剩余 **{eta:.1f} 分钟**，适用规则 **{'A' if eta <= 90 else 'B'}**。",
        "",
        "估算取剩余工作量除以进程数与单个最长组中位数的较大值。解析无界判定几乎不耗时。已在执行的任务按一个完整求解计入；慢种子、重复分片和末尾并发下降会影响实耗。",
        "",
        table(pd.DataFrame(timing)) if timing else "所有配置均已完成。",
        "",
        "### 缺失的精确单元",
        "",
        table(pd.DataFrame(missing)) if missing else "无。",
        "",
        "## 实验 2 统计诊断",
        "",
    ]
    un = d[d["mode"] == "empirical_unreg"]
    lines += [
        f"经验未正则化项中，{un.status.eq('unbounded').sum()} / {len(un)} 个原始目标为 −∞。不同期经验均值不相等，对第一期静态持仓与第二期价值函数加 cx、第二期静态持仓减 cx、第一期对冲加 c，所有局部残差不变，目标沿一个方向趋于 −∞。",
        "",
    ]
    for mode in MODES[1:]:
        g = core[core["mode"] == mode]
        change = g.pivot(index=["T", "n"], columns="r", values="mean_excess")
        increases = change.diff(axis=1).iloc[:, 1:] > 1e-10
        last = change[12] - change[10]
        lines += [
            f"{mode} 在各组的平均 ℓ₁ 范数为 {g.mean_l1.min():.5g}–{g.mean_l1.max():.5g}，平均修复为 {g.mean_repair.min():.3g}–{g.mean_repair.max():.3g}。固定期限及样本量的八条曲线中，{(~increases.any(axis=1)).sum()} 条平均超额逐阶不增。r=10→12 的均值变化范围为 {last.min():+.4g} 至 {last.max():+.4g}。",
            "",
        ]
    max_a = rates.loc[rates.family == "A", "l1"].max()
    lines += [
        f"实验 1 精确矩 Family A 的最大非恒定系数范数为 {max_a:.6g}。鲁棒估计在已测阶数上避免了这一量级的膨胀。有限阶数及部分种子的趋势只能检验定理 B 的经验预期，不能证明一致正则性、渐近速率或普遍排除 U 形曲线。",
        "",
        "### Sample split 实现审计",
        "",
        "run_exp2_stats.cell 按行将样本划为不重叠的两半。第一半估计 Chebyshev 矩，ChainSDP 将 sample_split 和 cheb_l1_robust 置于相同的非恒定系数惩罚分支，半径按训练样本数计算，常数项免罚。在本数据中，该惩罚控制了经验均值不匹配对应的线性方向。第二半完全不参与拟合。certifier.certify 先逐块验证并修复路径策略，再用独立留出矩重新计价，并加上跨期独立 Hoeffding 项 √[log(1/δ) Σₜ(2‖αₜ,₁:ᵣ‖₁)²/(2 n_eval)]。未使用凸序投影。",
        "",
        "### 各单元统计",
        "",
        "pct 列单位为 %。optimal 仅含严格的求解器 optimal 状态，其余有限解为 optimal_inaccurate。覆盖列为 0–1 比例，无界估计计作未覆盖，其他数值汇总仅使用有限观测。对全部快照统一使用实验 1 最新连续参考价及其严格上端。",
        "",
        table(core),
        "",
        "## 实验 1，Family A",
        "",
        "η = −slope(log(error), log(r))。差值 Dᵣ = Vᵣ_raw − V₂ᵣ_raw 不依赖参考价；D₂/D₄ 是本次扫阶中可计算的相邻倍阶差比。",
        "",
    ]
    slopes = []
    for key, g in rates[rates.family == "A"].groupby(["T", "K", "cone"]):
        g = g.sort_values("r").set_index("r")
        row = dict(zip(["T", "K", "cone"], key))
        for col in ["cert_value", "raw_value"]:
            for cutoff in [2, 4]:
                part = g[g.index >= cutoff]
                errors = part[col] - part.reference
                row[f"η_{col[:4]}_r≥{cutoff}"] = (
                    -np.polyfit(np.log(part.index), np.log(errors), 1)[0]
                    if (errors > 0).all()
                    else np.nan
                )
        for r in [2, 4, 6]:
            row[f"D{r}"] = g.loc[r, "raw_value"] - g.loc[2 * r, "raw_value"]
        row["D2/D4"] = row["D2"] / row["D4"]
        slopes.append(row)
    lines += [
        table(pd.DataFrame(slopes)),
        "",
        "## 实验 1，Family B，K=0",
        "",
        "同一对边际共享精确矩与 SDP 证书。两个锥分别列出证书价及其超过较高真价的剩余误差。",
        "",
    ]
    brow = []
    for (t, r), g in rates.query("family!='A' and K==0").groupby(["T", "r"]):
        lo = g.reference.min()
        hi = g.reference.max()
        row = {"T": t, "r": r, "max V*": hi, "min V*": lo, "information gap": hi - lo}
        for cone, p in g.groupby("cone"):
            assert p.cert_value.nunique() == 1
            row[cone] = p.cert_value.iloc[0]
            row[cone + " residual"] = p.cert_value.iloc[0] - hi
        brow.append(row)
    lines += [table(pd.DataFrame(brow)), ""]
    report = "\n".join(lines)
    (RES / "interim_summary.md").write_text(report)
    print(report, end="", flush=True)


if __name__ == "__main__":
    main()
