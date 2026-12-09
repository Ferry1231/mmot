"""Validate R3 deliverables and print the full Markdown report, including cell tables."""

import csv
import hashlib
import json
import re
import subprocess
from pathlib import Path
from fractions import Fraction as F
from datetime import datetime, timezone
from common import ROOT, OUT, pd, save
from r3_audit import archive


def read(name):
    return pd.read_csv(OUT / (name + ".csv"), float_precision="round_trip")


def compact(df):
    return df.to_markdown(index=False, floatfmt=".6g", missingval="—").replace(
        "nan ", "— "
    )


def verbatim(path, cols=None):
    with path.open() as src:
        rows = csv.DictReader(src)
        cols = cols or rows.fieldnames

        def line(values):
            return (
                "| "
                + " | ".join(
                    str(v).replace("|", r"\|").replace("\n", " ") for v in values
                )
                + " |"
            )

        return "\n".join(
            [line(cols), line(["---"] * len(cols))]
            + [line(row[k] for k in cols) for row in rows]
        )


def logs():
    names = {
        "E0 R2": "e0_run.log",
        "E1 R2": "e1_run.log",
        "E2 R2": "e2_run.log",
        "H1-cont initial audit and 32 fits": "r3_cont.log",
        "H1-cont refined grid": "r3_refinement.log",
        "E3 statistical sweep": "r3_stats.log",
        "E3 neural tuning and Pareto baselines": "r3_pareto.log",
        "E4 primary sweep": "r3_scaling.log",
        "E4 calibrated entropic grids": "r3_scaling_grid_refresh.log",
        "Four replays including PGD": "r3_witness_replay.jsonl",
        "Four standard-library replays": "r3_stdlib_replay.jsonl",
        "pytest": "r3_pytest.log",
    }
    dest = OUT / "r3_wall_clock.csv"
    if dest.exists():
        return
    rows = []
    for phase, file in names.items():
        p = OUT / file
        start = int(subprocess.check_output(["stat", "-c", "%W", p], text=True))
        end = p.stat().st_mtime
        match = re.findall(r"wall_seconds ([0-9.]+)", p.read_text())
        rows.append(
            dict(
                phase=phase,
                start_utc=datetime.fromtimestamp(start, timezone.utc).isoformat(),
                seconds=float(match[-1]) if match else round(end - start, 1),
                clock="perf_counter"
                if match
                else "first log creation to last write, ~1 s precision",
            )
        )
    save(rows, dest.name)


def validate():
    assert archive() == 60
    before = json.loads((OUT / "archive_audit_before.json").read_text())
    after = {
        key: [
            (ROOT / key).stat().st_mtime_ns,
            hashlib.sha256((ROOT / key).read_bytes()).hexdigest(),
        ]
        for key in before
    }
    assert before == after
    (OUT / "archive_audit_after.json").write_text(json.dumps(after, indent=2) + "\n")
    a = read("e3_stats_upgraded")
    s = read("e3_stats_summary")
    b = read("e3_poc_pareto_raw")
    p = read("e3_poc_pareto_summary")
    e = read("e4_scaling_extended")
    acc = read("e4_equal_accuracy")
    keys = ["family", "T", "r", "n", "method", "seed"]
    assert (
        len(a) == 11360
        and not a.duplicated(keys).any()
        and not b.duplicated(keys).any()
    )
    assert a.exact_moment_r_value.notna().all()
    assert (
        len(s) == 528
        and len(b) == 1398
        and len(p) == 228
        and len(e) == 45
        and len(acc) == 36
    )
    assert (
        e.groupby(["T", "r", "method"]).size().max() == 1
        and len(read("e4_equal_accuracy_degrees")) == 90
    )
    assert (
        s.seeds.sum() == len(a)
        and (s.cp95_low <= s.coverage).all()
        and (s.cp95_high >= s.coverage).all()
    )
    assert b.observed_max_pgd_violation.notna().all()
    assert (
        b.loc[b.certified, "cert_value"].notna().all()
        and b.loc[~b.certified, "cert_value"].isna().all()
    )
    for (f, t, r, n), g in a.groupby(["family", "T", "r", "n"]):
        seeds = set(range(30 if f == "A" else 20))
        assert all(set(group.seed) == seeds for _, group in g.groupby("method"))
    assert set(b.groupby(["family", "T", "n", "method", "r"]).seed.nunique()) == {1, 10}
    reps = [
        json.loads(l)
        for l in (OUT / "r3_witness_replay.jsonl").read_text().splitlines()
    ]
    std = [
        json.loads(l) for l in (OUT / "r3_stdlib_replay.jsonl").read_text().splitlines()
    ]
    assert len(reps) == len(std) == 4
    for v, raw in zip(reps, std):
        assert (
            v["objective"]
            == raw["objective"]
            == json.loads((ROOT / v["file"]).read_text())["objective"]
        )
        assert v["audit"] == {"local": 0.0, "global_path": 0.0}
    return a, s, b, p, e, acc, reps


def main():
    a, s, b, p, e, acc, reps = validate()
    logs()
    text = [
        "# Stage R3 实验汇总",
        "H1-cont 的路径相关性通过了静态差距检验。三期、四期的连续总体参考区间相对宽度分别为 1.07% 和 1.24%。指定的 Beta(5,5) 卷积在全实线上为 C³，四阶光滑条件未通过。",
        "E3 中全部有统计保证的估计器在本次种子上覆盖了参考上端。仅作相同均值平移的估计器出现无界解，凸序投影的未校正价格也出现欠覆盖。E4 的两种链式 SOS 均完成 T=32、r=4 和 6。完整机器可读结果位于本目录。",
    ]

    def section(title, body):
        text.extend(["## " + title, body])

    r2 = (
        (OUT / "CHECKPOINT_R2.md")
        .read_text()
        .split("## E0", 1)[1]
        .split("归档审计通过")[0]
        .strip()
    )
    section("E0–E2 已批准的基线结果", "## E0" + r2)
    section(
        "E1 配对 tie-break 审计",
        "每个家族内按 T、r、锥逐行匹配。价格为未计惩罚的已修复证书。62 对全部有有效价格。最大静态系数范数在三个家族均下降；H2a 的严格 optimal 次数下降，最大修复上升。\n\n"
        + verbatim(OUT / "e1_tiebreak_check.csv"),
    )
    ref = json.loads((OUT / "e1_h1_cont_references.json").read_text())
    cols = [
        "T",
        "explicit_generating_price",
        "ref_lower",
        "refined_spline_upper",
        "ref_upper",
        "jensen",
        "static_gap",
        "jensen_gap",
        "relative_width",
    ]
    frame = pd.DataFrame(
        [
            {k: (float(F(v[k])) if isinstance(v[k], str) else v[k]) for k in cols}
            for v in ref
        ]
    )
    section(
        "H1-cont 的构造、正则性及参考价格",
        "令 Xₜ=Dₜ+U，U=(2B−1)/25，B 服从 Beta(5,5)，并与整条 D 路径独立。在包含 D 历史和 U 的滤过下，预测下一步的条件均值为 Dₜ+U；条件期望的塔性质给出 X 的自然滤过鞅性。最大支撑半径为 1439/1600=0.899375。日期矩由二项式展开、Beta 有理幂矩和 Chebyshev 整数系数精确计算。\n\n"
        "每一对相邻日期允许至少两种转移。第一种保留同一 U。第二种在下一期抽取独立的新噪声，给定当前 x，以 (p±x/a)/2 的概率选择 ±a，余下 1−p 的概率选择 0。所有支撑端点满足 |x|≤pa。对称性保证新旧边际相同，两种核在下一步噪声是否等于当前噪声这一事件上给出不同概率。\n\n"
        "单个带内的密度是常数乘以 (b²−u²)⁴，其中 b=1/25。各带互不重叠。零延拓在每个端点有四重零点，前三阶导数连续，第四阶导数从非零常数跳至零。带内密度为多项式。\n\n"
        "显式生成价格由原 H1 转移的有限路径和与噪声的精确绝对值积分给出。为收紧 L，先用收益 E|平均 D+U| 求最优离散鞅，再添加独立的同一 U；单纯形基经有理数重建，逐条核对路径质量、边际和鞅等式。静态差距采用一个可行的共单调离散标签耦合加共享 U 的精确价格，是去掉鞅约束后价格差距的下界。\n\n"
        "独立样条上界先按标签拟合，再将每个支撑带分成 8 个对冲区间、33 个静态结点。每条标签路径及两个收益符号均经有理最短路重算，现金补足最大负余量。线性段的最小值位于端点，故段间误差为零；帽函数的总体积分由精确 Beta 看涨期望给出。最终 U 取该价格与严格验证的总体 SOS 上界之小者。所有端点、上界来源和有理修复均记录在 e1_h1_cont_references.json。\n\n"
        + compact(frame),
    )
    c = read("e1_h1_cont_check")
    section(
        "H1-cont 精确矩对照",
        compact(
            c[
                ["T", "r", "method", "status", "cert_value", "repair", "static_l1_norm"]
            ].sort_values(["T", "r", "method"])
        ),
    )
    total = (
        a.groupby("method")
        .agg(
            planned=("status", "size"),
            population_prices=("cert_value", "count"),
            plugin_prices=("plugin_value", "count"),
            certified_covered=("covered_ref_upper", "sum"),
            plugin_covered=("plugin_covered_ref_upper", "sum"),
        )
        .reset_index()
    )
    section(
        "E3A 同种子有限样本",
        "每个家族、日期、n、种子共用同一组独立边际抽样，两个阶数共用八阶矩的对应前缀。Family A 重放归档随机数流，用 30 个种子；其余每格 20 个。δ=0.05。统计目标是覆盖参考上端。无价格计入规划分母；每格给出双侧精确 Clopper–Pearson 区间。相同种子价差的均值、中位数和有效对数另存 e3_paired_differences.csv。\n\n"
        "sample_split 用前半样本做 Chebyshev ℓ₁ 正则化训练，后半样本评价静态组合，再加入该组合的单侧 Hoeffding 余量。sample_jensen 使用各日期的独立抽样及精确二进制值。解析 Jensen 不拟合多项式，系数范数留空。\n\n"
        "共同均值估计器把每期平移到各期均值的平均值。投影法按排序分位数从后向前做相对于下一期的单步 W₂ 凸序投影。未校正价格只按经验分布计价。认证行加上每期的精确 W₁ 投影位移与 DKW 半径，两者都乘以该期可证明的导数上界 Σj²|αⱼ|。路径可行性与总体价格保证分别标识。各期理论现金余量取该日期各分支的最大值；实际余量为向外取整后真实入账的现金增量。\n\n"
        + compact(total),
    )
    choice = read("e3_neural_tuning")
    chosen = choice[choice.selected]
    section(
        "E3B 神经训练与认证价格",
        "每个家族和 T 用八组超参数在总体模型上调参。训练目标的期望以 32,768 个固定总体抽样点近似，静态网络的总体评估使用精确铰链积分。预先固定选择分数为观测 PGD 违约加全路径 Lipschitz 上界除以 16，对应 17 点覆盖网格的半格宽。训练、调参与有限样本价格只使用其声明的信息预算。\n\n"
        "样本神经网络的统计余量用各静态网络的谱范数乘积和 DKW 界。静态网络权重逐个转为有理数，连续路径覆盖用向外取整区间算术。网格 LP 与结构化熵方法采用运行和增广状态；Family A 估计初始格点权重，H 系列用对称离散族校准末期质量，H1-cont 另从各期观测拟合三点噪声权重。两者的插值对冲只记录网格价格及连续路径 PGD。所有原始策略的全路径诊断采用 100,000 个均匀点和 200 个 PGD 起点；Jensen 与常数策略的零违约由解析不等式直接给出。\n\n"
        + compact(
            chosen[
                [
                    "family",
                    "T",
                    "penalty",
                    "steps",
                    "observed_max_pgd_violation",
                    "lipschitz_bound",
                    "selection_score",
                ]
            ]
        ),
    )
    section(
        "E3B 有限样本价格和开销",
        "下表在 n=5,000 的可用家族、T、阶数和种子上取中位数。不同收益量纲下的绝对价格应在同一家族内比较，附录提供全部逐格值。cert_overhead 为未截顶认证价减原始静态价格。总超额区间两端分别为 max(0,cert−U) 和 cert−L。PGD 属于观测违约，有限搜索可能漏掉更大的违约。\n\n"
        + compact(
            b[b.n > 0]
            .groupby("method")
            .agg(
                records=("method", "size"),
                certified=("certified", "sum"),
                raw=("raw_value", "median"),
                pgd=("observed_max_pgd_violation", "median"),
                cert=("cert_value", "median"),
                capped=("capped_cert_value", "median"),
                overhead=("cert_overhead", "median"),
            )
            .reset_index()
        ),
    )
    section(
        "E4 固定支撑、独立进程计时",
        "Family S 的初始半径为 0.10，独立对称步长为 0.50/(T−1)。每个日期的支撑落在 [−0.60,0.60]。求解用 CPU float64，每个 worker 的 BLAS 单线程。链式和稠密 SOS 的 λ=10⁻⁵，总体价格不含惩罚。结构化熵基准每个 T 运行一次，在严格扩张的三点对称价格格上匹配各期真实 E|X|，保留路径运行和。三点近似的连续价格精度未作认证。\n\n"
        "稠密模型进程包含建模及求解在内受 120 秒墙钟和 8 GiB 虚拟地址空间限制。RSS 是驻留内存，达到虚拟内存限制时可低于 8 GiB。提前退出的行保留实测总耗时及峰值 RSS，未产生的证书大小留空。成功的见证大小取完整紧凑 JSON 的实际字节数，有理位长覆盖分子和分母。各阶段总时间包括构建、验证及见证序列化。\n\n"
        + compact(
            e[
                [
                    "T",
                    "r",
                    "method",
                    "status",
                    "total_seconds",
                    "peak_rss_mb",
                    "witness_json_bytes",
                ]
            ].sort_values(["T", "r", "method"])
        ),
    )
    section(
        "E4 等精度探测",
        "每个家族、T、方法均运行 r=2,4,6,8,10。以 (cert−L)/L≤ε 作为可证明的命中条件。S 的 L 是显式随机游走平均价的精确 Beta 积分；U 取 Jensen 与可用总体证书中最小者。H1 的二元中间转移固定历史质量，末期三元转移的可用非零质量按边际收益从高到低分配，给出精确最优价格。扩展的 H1 半径（1/64 单位）在 T=2 时为 8,55，在 T=8 时为 2,4,7,11,17,25,37,55。未命中表示这个参考区间和测试的五个阶数不足以证明所需误差。\n\n"
        + compact(
            acc[
                [
                    "family",
                    "T",
                    "method",
                    "epsilon_rel",
                    "r_star",
                    "status",
                    "cumulative_seconds",
                    "peak_rss_mb",
                ]
            ]
        ),
    )
    replay = pd.DataFrame(
        [
            dict(
                witness=Path(x["file"]).name,
                objective=x["objective"],
                local=x["audit"]["local"],
                global_path=x["audit"]["global_path"],
            )
            for x in reps
        ]
    )
    section(
        "四份独立证书回放",
        replay.to_markdown(index=False, disable_numparse=True)
        + "\n\n四个精确价格均与存档十进制字符串逐字符相等。python3 -S 禁用 site-packages 后重复执行标准库有理检查，逐项验证 Gram、现金增量、经验矩与向外统计半径。另一次完整运行用 NumPy 做随机路径和 PGD 审计，两次均未导入优化求解器。",
    )
    counts = []
    for name in [
        "e0_familyA_baselines",
        "e1_hard_exact_sweep",
        "e1_h1_cont_check",
        "e2_bernstein_lp",
        "e3_stats_upgraded",
        "e3_neural_tuning",
        "e3_poc_pareto_raw",
        "e4_scaling_extended",
        "e4_equal_accuracy_degrees",
    ]:
        d = read(name)
        verify = (
            d.verification.fillna("no verification field").value_counts().to_dict()
            if "verification" in d
            else {}
        )
        counts.append(
            dict(
                table=name,
                rows=len(d),
                solver_status=json.dumps(
                    d.status.value_counts().to_dict(), sort_keys=True
                ),
                verification_status=json.dumps(verify, sort_keys=True),
            )
        )
    section(
        "求解、验证与归档",
        compact(pd.DataFrame(counts))
        + "\n\n分母按输出行计。凸序投影的校正行与未校正行复用同一次求解；E3B、E4 等精度表也复用相同拟合。E0 有重用的归档行。脚本保留求解器的原始退出状态。11 个共同均值估计器出现 CLARABEL SolverError，另有 68 个 unbounded 与 18 个 unbounded_inaccurate。其余有价格的 plug-in 行只通过了路径验证。\n\n"
        + (OUT / "r3_pytest.log").read_text().splitlines()[-1]
        + "。60/60 个封存文件的 SHA-256 与纳秒修改时间逐项一致。两份审计清单为 archive_audit_before.json 和 archive_audit_after.json。",
    )
    section(
        "墙钟耗时",
        verbatim(OUT / "r3_wall_clock.csv")
        + "\n\nE3 统计、Pareto、E4 及部分回放并发执行，表中耗时存在重叠。E0 日志对应主扫，R2 的附加历史行取自已封存数据。",
    )
    section(
        "复现顺序",
        "从仓库根目录运行 scripts/revision 下的脚本。先运行 r3_audit.py、r3_cont.py、r3_reference_refine.py 和 r3_finalize_reference.py，得到最终的连续参考区间。然后运行 r3_stats.py、r3_pareto.py、r3_pareto.py combine 与 r3_scaling.py。统计与 Pareto 脚本按种子缓存已完成的行；aggregate 子命令可用最终参考值重新计算全部覆盖统计。固定单线程环境后运行 pytest 与下方两次回放，最后运行 r3_summary.py 输出本报告。"
        "\n\n```bash\nexport OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1\npython3 -m pytest -q\npython3 -S scripts/revision/check_witness_standalone.py --no-pgd results/revision/witness_*.json\npython3 scripts/revision/check_witness_standalone.py results/revision/witness_*.json\n```",
    )
    section(
        "完整逐格汇总",
        "以下逐格表中的数值字符串直接取自对应 CSV。种子级原始结果分别保存在 e3_stats_upgraded.csv 和 e3_poc_pareto_raw.csv。",
    )
    for name in ["e3_stats_summary", "e3_poc_pareto_summary"]:
        text.extend(["### " + name + ".csv", verbatim(OUT / (name + ".csv"))])
    summary = "\n\n".join(text) + "\n"
    (OUT / "REVISION_SUMMARY.md").write_text(summary)
    print(summary, end="")


if __name__ == "__main__":
    main()
