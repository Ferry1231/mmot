"""Read all published campaign tables, verify the design, print the full Markdown report."""

from campaign import F, pd, np, OUT
from final_audit import run as audit
import json, re, csv


def read(name):
    return pd.read_csv(OUT / (name + ".csv"), float_precision="round_trip")


def fmt(v):
    if v is None or pd.isna(v):
        return "—"
    if isinstance(v, (int, np.integer)):
        return str(v)
    if isinstance(v, (float, np.floating)):
        return f"{v:.4g}"
    return str(v)


def table(name, columns, rows):
    s = [[fmt(v) for v in row] for row in rows]
    path = OUT / (name + ".csv")
    with path.open("w", newline="") as fp:
        writer = csv.writer(fp, lineterminator="\n")
        writer.writerow(columns)
        writer.writerows(s)

    def line(row):
        return "| " + " | ".join(row) + " |"

    with path.open() as fp:
        header, *body = csv.reader(fp)
    return "\n".join(
        [line(header), line(["---"] * len(header))] + [line(v) for v in body]
    )


def exact_counts(d):
    return "、".join(f"{s} {n}" for s, n in d.status.value_counts().items())


def validate():
    eig = read("o1_jackson_eigenvalues")
    assert (
        len(eig) == 420
        and (eig.identity_discrepancy == 0).all()
        and (eig.tensor_coefficient_discrepancy == 0).all()
        and eig.quadratic_bound.all()
    )
    assert len(read("o1_lipschitz_preservation")) == 30
    nr = read("o1_neumann_sos_rates")
    assert (
        len(nr[nr.section == "transfer"]) == 160
        and len(nr[nr.section == "operator"]) == 60
    )
    assert (nr.loc[nr.section == "transfer", "inverse_negative_part_exact"] == 0).all()
    a = read("o1_familyB_lipschitz_alignment")
    assert len(a) == 36 and a.near_optimal.all()
    sc = read("o2_screening")
    o2 = read("o2_separation_sweep")
    assert (
        len(sc) == 16
        and len(o2) == 704
        and not o2.duplicated(
            ["family", "T", "r", "payoff", "method", "tie_break"]
        ).any()
    )
    assert o2.verification.eq("verified").all()
    o3 = read("o3_dual_regularity")
    assert len(o3) == 120
    tune = read("o4_chain_neural_tuning")
    o4 = read("o4_chain_neural_comparison")
    assert len(tune) == 36 and tune.selected.sum() == 6 and len(o4) == 720
    assert o4.groupby(["family", "T", "n", "method", "r"]).seed.nunique().eq(10).all()
    assert o4.cert_value.notna().all()
    for row in o4[o4.method == "chain_neural"].itertuples():
        blk = json.loads(row.block_ledger)
        assert max(v["nodes"] for v in blk) == 33**3
        rep = sum(
            max(F(b["repair_exact"]) for b in blk if b["date"] == j)
            for j in range(1, row.T + 1)
        )
        assert abs(float(rep) - row.repair) < 1e-12
    e = read("o5_h1_long_degrees")
    eq = read("o5_h1_long_equal_accuracy")
    assert len(e) == 81 and len(eq) == 45 and e.verification.eq("verified").all()
    assert len(read("o5_pure_stat_slopes")) == 48
    o6 = read("o6_smile_benchmark")
    assert (
        len(o6) == 520
        and o6.groupby(["T", "n", "payoff", "method"]).seed.nunique().eq(10).all()
    )
    witness = json.loads((OUT / "witness_smile_sample.json").read_text())
    replay = json.loads((OUT / "o6_replay.json").read_text())
    assert (
        witness["objective"] == replay["objective"]
        and replay["stdlib_only"]
        and replay["local"] == replay["global_path"] == 0
    )
    assert (o6.loc[o6.certified, "certified_decimal"].notna()).all()
    return sc, o2, o3, o4, e, eq, o6


def main():
    sc, o2, o3, o4, e, eq, o6 = validate()
    evidence = audit()
    s = [
        "# Oral Upgrade 实验与数学核验报告",
        "**O1 总闸门未通过。** 指定核的代数恒等式和修正后的 Family B 闭式链式对偶均通过。有限阶光滑传递的实测速率未达到二阶，小阶数、有限网格和有限函数集也不足以证明全函数类的锐常数或推广定理。",
    ]

    def section(name, text):
        s.extend(["## " + name, text])

    alg = read("o1_familyB_lipschitz_alignment")
    l = read("o1_lipschitz_preservation")
    ops = read("o1_operator_norm_enclosures")
    rates = read("o1_rate_fits")
    o1rows = []
    for name, g in l.groupby("function"):
        slope = np.polyfit(np.log(g.k.tail(3)), np.log(g.error.tail(3)), 1)[0]
        label = {
            "0": "∣x∣",
            "0.15": "∣x−0.15∣",
            "0.9": "∣x−0.9∣",
            "butterfly": "(0.25−∣x∣)₊",
            "sqrt": "√(x²+0.01)",
        }[name]
        o1rows.append([label, slope, g.derivative_ratio.max(), g.l1_bound_ratio.max()])
    section(
        "O1 · Jackson–Neumann 与 Family B",
        "**O1-a 通过。** m=2…6 的三角系数卷积给出 λ₀=1、λ₁=1−3/(2m²+1) 及指定二次界。Fejér 多项式在 θ±ψ 处的偶部与奇部平方相加，交叉项消失。4 组精确角度在 d=1,2,3 的 420 条指标记录均为零差异；张量展开有 2ᵈ 个 Schmüdgen 项，次数最多 2d(m−1)。**O1-b 的有限样本导数与 ℓ₁ 检查通过。** 下表的斜率取 k=32,64,128。最后一列分母为 (π/√6)‖(Jf)′‖∞。\n\n"
        + table(
            "summary_o1", ["函数", "误差斜率", "最大导数/Lip", "最大 ℓ₁/导数界"], o1rows
        )
        + "\n\n**O1-c 部分通过。** 60 组逆核测试区分了网格扩展矩阵的精确绝对行和与受限多项式空间的算子范数。前者按离散余弦卷积的对称性在原点达到，已用区间算术包围。令 qⱼ=1−λⱼ。在测试范围 qⱼ 单调凸，反转系数作 Fejér 求和得到非负核，交错平移的权重总变差为 qₖ，单模 cos(kθ) 取等。张量逐轴相减给出上界 d qₖ，下界为 1−λₖᵈ。由角度方向 Bernstein 二阶导数界还得到充分条件 k/m≤√(4/(3π²d))。"
        + f"测试中 {int(ops.half_contraction_proved.sum())}/{len(ops)} 个不同 (d,m,k) 由逐轴界证明收缩≤1/2，{int(ops.half_contraction_disproved.sum())} 个被单模反驳。多维普适锐阈值未确定。"
        + "\n\n四类仿射传递均为两坐标的脊函数。对脊变量作 Jackson 平滑后精确仿射拉回，按张量乘子求逆，第三坐标保留为空闲维。以有理系数区间、导数实根隔离和 Bernstein 细分检验后，160/160 个实例的逆核负部精确为零，所需余量全部来自逼近误差。另以先仿射拉回、后作张量 Jackson 的次序在 512/1024 网格交叉核对 160 格，见 o1_tensor_after_pullback.csv。全扫 Lipschitz 斜率范围 "
        + f"{rates[rates.function.isin(['difference', '0.15'])].slope.min():.2f} 至 {rates[rates.function.isin(['difference', '0.15'])].slope.max():.2f}，光滑斜率范围 {rates[~rates.function.isin(['difference', '0.15'])].slope.min():.2f} 至 {rates[~rates.function.isin(['difference', '0.15'])].slope.max():.2f}。"
        + "\n\n**O1-d 通过。** 取 αₜ=|x|/T、hₜ=0、Uₜ=|ts−x|/T。代入后 R₁=0；内期残差为 (|x|+|ts−x|−|ts|)/T，末期残差再加 |s|∓s。三角不等式在整个连续盒成立，原点取等。ΣLip(αₜ)=1，Lip(Uₜ)=√(t²+1)/T≤√5/2。在生成鞅上 E|Xₜ−X₁|≤σ√(t−1)，分别对各期绝对值和路径均价用三角不等式，得到目标差距≤2σ τ̄。36/36 个实例另以精确参考下端和根式的有理下包围独立验证，观测目标差距上界最大为 0.00219727。对各期同一闭式对偶作 k=r、m=4r 的 Jackson 平滑及逆核认证，逐分支用有理 Bernstein 下界修复，末期取最大值。相对于闭式价格的认证增量范围从 r=2 的 "
        + f"[{alg.query('r==2').certified_minus_closed_form.min():.4f}, {alg.query('r==2').certified_minus_closed_form.max():.4f}] 缩至 r=12 的 [{alg.query('r==12').certified_minus_closed_form.min():.4f}, {alg.query('r==12').certified_minus_closed_form.max():.4f}]；逐格有理价格和现金见 o1_familyB_lipschitz_alignment.csv。",
    )
    rr = read("o2_separation_rates")
    poly_rates = rr[
        rr.screen_pass
        & rr.payoff.ne("huber")
        & rr.method.isin(["schmudgen", "putinar"])
    ]
    poly_hits = poly_rates.groupby(
        ["family", "T", "payoff"]
    ).exact_below_1e7_at_r6.any()
    rows = []
    for _, r in sc[sc.passed].sort_values(["payoff", "family", "T"]).iterrows():
        vals = rr[
            (rr.family == r.family)
            & (rr["T"] == r["T"])
            & (rr.payoff == r.payoff)
            & (rr.tie_break == 0)
        ].set_index("method")
        rows.append(
            [
                r.family,
                r["T"],
                r.payoff,
                100 * r.gap,
                *[
                    vals.at[m, "eta"]
                    for m in ["schmudgen", "putinar", "lp0", "lp2", "lp4"]
                ],
            ]
        )
    section(
        "O2 · 动态 SOS 与 Bernstein LP",
        f"16 个候选中 {sc.passed.sum()} 个通过内支撑、可行鞅、耦合非唯一、静动态差距≥15%和宽度<0.2% 的筛选。离散价格用完整路径 LP 的有理可行原始解与对偶解锁定。连续 Huber 的三、四期区间宽度为 "
        + "、".join(
            f"{x:.3f}%"
            for x in sc[sc.family.eq("H1-cont")].sort_values("T").relative_width * 100
        )
        + "。下表给出 λ=0、相对于参考下端的证书超额拟合指数 η；LP+2/+4 增加控制网次数。r=2 遇三次或四次原收益时，终端证书最低采用四次，静态矩和决策阶数仍为二次。\n\n"
        + table(
            "summary_o2",
            ["边际", "T", "收益", "静态差距%", "Schm.", "Put.", "LP", "LP+2", "LP+4"],
            rows,
        )
        + f"\n\n704/704 个价格通过有理验证（{exact_counts(o2)}）。两种 λ、静态消融及 1/2/5% 精度的最小阶数和 LP/SOS 阶数比见 o2_separation_rates.csv，空格表示扫到的最大阶数仍未命中。通过筛选的 {len(poly_hits)} 个多项式实例中，{int(poly_hits.sum())} 个在 r≤6 至少有一个 SOS 价格与真值差小于 10⁻⁷。二期固定二次残差的现金修复例中，SOS 修复严格为零，Bernstein 第 r/2 个控制点为 −1/(r−1)，八个偶数阶均精确取等。该例证明固定残差的饱和；对允许重新优化全部对偶的动态 MMOT，表中指数是实例结果。",
    )
    sub = o3[(o3.family == "S1") & (o3.r == 10) & o3.domain.eq("full")].sort_values("T")
    env = read("o3_concave_envelopes")
    en = (
        env[(env.r == 10) & (env.grid == 129)]
        .groupby("T")[["envelope_xx", "envelope_ss"]]
        .max()
    )
    section(
        "O3 · 对偶正则性",
        "四个系列各取五个时域、三个阶数，使用 λ=10⁻⁵。逐日分别测量边际支撑与全盒 Lobatto 网格上的最大导数；有限网格最大值是连续上确界的下界。S1 在 O3/O4 取离散 H1 的 Huber 收益。下表为 S1、r=10 的全盒结果，最后一列是对该静态头独立作 129 点后向凹包得到的最大 x 二阶差商。\n\n"
        + table(
            "summary_o3",
            [
                "T",
                "Σ‖α′‖",
                "max‖α″‖",
                "max‖∇U‖",
                "max‖∇²U‖",
                "max‖∂ₓh‖",
                "Σ‖α‖₁",
                "凹包 xx",
            ],
            [
                [
                    int(r["T"]),
                    r.sum_alpha_d1,
                    r.max_alpha_d2,
                    r.max_U_grad,
                    r.max_U_hess,
                    r.max_h_dx,
                    r.sum_alpha_l1,
                    en.at[r["T"], "envelope_xx"],
                ]
                for _, r in sub.iterrows()
            ],
        )
        + "\n\n全盒静态导数和随 T 非单调。拟合对偶存在支撑外振荡，凹包还受网格尺度影响。一致 O(1) 与无条件 C¹,¹ 正则性闸门未通过。逐日、分域和三种凹包分辨率已单列归档。",
    )
    rows = []
    for (n, m), g in o4.groupby(["n", "method"]):
        rows.append(
            [
                int(n),
                m,
                len(g),
                g.raw_value.median(),
                g.local_pgd.median(),
                g.repair.median(),
                g.cert_value.median(),
                g.capped_cert_value.median(),
                g.verify_seconds.median(),
            ]
        )
    section(
        "O4 · 同权重局部与全路径神经证书",
        "先在精确边际上调 3 个惩罚、2 个宽度。每个神经头用 2,000 步训练；静态期望梯度按离散质量或 Beta 截断矩计算，残差按各局部盒独立均匀抽样。每个信息设置有 10 个配对种子。精确边际的多项式求解是确定性的，十行共用同一解；神经网络按种子分别训练。全路径基准使用相同训练权重以隔离覆盖方法。局部网格最大值从二进制权重与有理坐标用整数重算，谱范数根式向上包围。三维内期每块 35,937 点，末期分支修复取最大。表中为中位数，n=0 表示精确边际。\n\n"
        + table(
            "summary_o4",
            [
                "n",
                "方法",
                "行",
                "原价",
                "局部PGD",
                "修复",
                "认证价",
                "截顶价",
                "验证秒",
            ],
            rows,
        )
        + "\n\n局部化消除了单块指数网格，但逐期累加的保守谱界使本次局部神经认证价高于配对全路径方法的中位数。局部 PGD 仅为诊断。",
    )
    tr = read("o5_h1_long_reference").sort_values("T")
    rows = []
    for _, r in tr.iterrows():
        t = int(r["T"])
        hits = []
        for m in ["schmudgen", "putinar", "lp0"]:
            v = eq[(eq["T"] == t) & (eq.method == m)].sort_values(
                "epsilon", ascending=False
            )
            hits.append(
                "/".join("–" if pd.isna(x) else str(int(x)) for x in v.r_star)
                if len(v)
                else "仅固定阶"
            )
        secs = e[(e["T"] == t) & (e.r == 6)].set_index("method").total_seconds
        rows.append(
            [
                t,
                float(F(r.lower)),
                100 * r.gap,
                100 * r.zero_crossing,
                *hits,
                "/".join(f"{secs[m]:.2f}" for m in ["schmudgen", "putinar", "lp0"]),
            ]
        )
    br = json.loads((OUT / "o5_h1_cont_tight_bracket.json").read_text())
    stat = read("o5_pure_stat_slopes")
    section(
        "O5 · 长时域、连续参考与统计斜率",
        "H1-long 各期二元支撑严格扩张，末期另有零原子。所有 T 的支撑半径至多为 215/256。按现价及运行和传播有理占用质量，最后一期剩余的非零质量按收益斜率分配，给出原始与对偶相等的精确 LP 值。表中给出达到 5%/2%/1% 的最小 r，– 表示 r≤10 无命中。固定 r=6 时间含建模、验证及见证处理。\n\n"
        + table(
            "summary_o5_horizon",
            ["T", "真值", "静态差距%", "穿零%", "Schm.", "Put.", "LP", "r=6 秒 S/P/LP"],
            rows,
        )
        + "\n\nH1-cont 将真实噪声幅值切分为层，逐期在所选带内抽取真实条件 Beta 值，再保持条件均值随机舍入到端点。端点至下一期带中心的转移由有理 LP 提供，逐行校验质量、边际与鞅等式。对标签历史条件应用 Jensen 给出连续可行下界。固定阶总耗时对 T 的对数斜率在 r=4 为 1.12–1.28，在 r=6 为 1.45–2.00，本次计时未给出统一线性运行时间律。独立支撑网格上界逐项补偿连续对冲插值的负协方差。\n\n"
        + table(
            "summary_o5_cont",
            ["T", "可行 L", "r=12 SOS U", "最紧 U", "SOS 配对宽度%", "最紧宽度%"],
            [
                [
                    r["T"],
                    float(F(r["lower"])),
                    float(F(r["r12_sos_upper"])),
                    float(F(r["upper"])),
                    100 * r["r12_only_width"],
                    100 * r["relative_width"],
                ]
                for r in br
            ],
        )
        + f"\n\nr=12 全盒 SOS 配对有 {sum(v['r12_pair_passed'] for v in br)}/2 个时域达到 0.3% 门槛。允许其他经验证的上界后有 {sum(v['passed'] for v in br)}/2 个达到。"
        + "\n\n纯统计超额直接减同阶总体证书。四个 n 共用重新抽取的种子索引，使用 5,000 次配对 bootstrap。逐格对数斜率和区间见 o5_pure_stat_slopes.csv；下表为 42 个修订数据格汇总，另有 6 个原 Exp 2 的 Family A 复算格。只读取指定的两份表，Family A 的可用总体阶数底价覆盖 T=3、r=6,8。\n\n"
        + table(
            "summary_o5_slopes",
            ["方法", "格", "斜率中位数", "最小", "最大", "95%区间含 −0.5"],
            [
                [
                    m,
                    len(g),
                    g.slope.median(),
                    g.slope.min(),
                    g.slope.max(),
                    int(g.includes_minus_half.sum()),
                ]
                for m, g in stat[stat.source == "revision"].groupby("method")
            ],
        ),
    )
    diag = read("o6_smile_marginals")
    o6rows = []
    for (kind, m), g in o6.groupby(["payoff", "method"]):
        prices = g.cert_value.fillna(g.plugin_value)
        o6rows.append(
            [
                kind,
                m,
                len(g),
                int(g.covered_ref_upper.sum()),
                prices.median(),
                g.solve_seconds.median(),
                g.verify_seconds.median(),
            ]
        )
    section(
        "O6 · 月度股票波动率微笑风险",
        "按指定 Heston 参数 κ=2、θ=v₀=0.04、ξ=0.5、ρ=−0.7 生成合成期限结构，每月四个子步。离散资产冲击对称，方差冲击与其相关；边缘缩步保持精确条件均值。得到的支撑半径≤0.875。所有日期核与相邻边际的看涨变换均经有理数检查。此为参数化 Heston 格点基准，未拟合真实市场报价。四、六月边际如下。\n\n"
        + table(
            "summary_o6_smile",
            ["月份", "偏度", "超额峰度", "IV K=.90", "ATM IV", "IV K=1.10"],
            [
                [
                    int(r.date),
                    r["skew"],
                    r.excess_kurtosis,
                    r["iv_K0.9"],
                    r["iv_K1.0"],
                    r["iv_K1.1"],
                ]
                for _, r in diag[(diag["T"] == 6) & diag.date.isin([4, 6])].iterrows()
            ],
        )
        + f"\n\n共 {len(diag)} 个时域–月份记录，其中 {int((diag['skew'] < 0).sum())} 个偏度为负，{int((diag.excess_kurtosis > 0).sum())} 个超额峰度为正。"
        + "\n\n每期独立抽样，n=1,000/5,000，各 10 种子。参考下端由精确 shadow 鞅核传播，固定精度向下舍入仅丢弃非负收益质量；上端取可用总体证书。覆盖指 ≥ 参考上端，低于上端仍可能落在区间内。Projected plug-in 只报告经验价。\n\n"
        + table(
            "summary_o6_risk",
            ["收益", "方法", "行", "覆盖", "价格中位数", "求解秒", "验证秒"],
            o6rows,
        )
        + f"\n\n有统计保障的方法共有 {int(o6.certified.sum())} 行，达到参考上端的有 {int(o6.loc[o6.certified, 'covered_ref_upper'].sum())} 行。投影 plug-in 的 {int((~o6.certified).sum())} 行中有 {int(o6.loc[~o6.certified, 'covered_ref_upper'].sum())} 行达到参考上端。",
    )
    replay = json.loads((OUT / "o6_replay.json").read_text())
    tests = (OUT / "pytest.md").read_text()
    test_line = re.findall(r"\d+ passed[^\n]*", tests)[-1]
    times = read("wall_clock")
    section(
        "回放、状态与完整性",
        f"python3 -S 的标准库回放重建有理 Gram、经验矩、统计半径和逐期现金，认证价为 {replay['objective']}。每个局部盒以及全路径各取 100,000 个随机点和 200 个 PGD 起点，最大观测违约分别为 {replay['local']:.1f}、{replay['global_path']:.1f}。测试结果为 {test_line}。\n\n"
        + table(
            "summary_status",
            ["模块/表", "行数", "退出状态"],
            [
                [name, len(d), exact_counts(d)]
                for name, d in [
                    ("O2", o2),
                    ("O3 拟合", o3[o3.domain == "full"]),
                    ("O4 调参", read("o4_chain_neural_tuning")),
                    ("O4 比较", o4),
                    ("O5 长时域", e),
                    ("O5 连续 r12", read("o5_cont_r12")),
                    ("O6", o6),
                ]
            ],
        )
        + "\n\n"
        + table(
            "summary_time",
            ["阶段", "墙钟秒"],
            times[["module", "wall_seconds"]].values.tolist(),
        )
        + "\n\n墙钟按各主实验的启动和交付计时。O1 的补充区间证明与其他主实验部分重叠，不能把各阶段和补算的时间直接相加。O2 额外的 512 网格敏感性探测在 64/128 网格已达筛选精度后停止。"
        + f"\n\n原始封存文件 {evidence['originals_hash_and_mtime']}/60 和 revision 目录 {evidence['revision_hash_and_mtime']}/{evidence['revision_hash_and_mtime']} 个文件的 SHA-256 与纳秒 mtime 逐项一致，其中 {evidence['revision_git_blobs']} 个 Git 路径另与 4955f3d 的 blob 逐字节一致。最初观察到 18 项论文改动；实际取哈希时已有 20 个论文路径与起始提交 e7e552e 内容不同，起始哈希见 execution_notes.json。并行的外部提交 c3c6a7d 更新了论文，起止快照共检测到 {len(evidence['observed_external_paper_differences'])} 个 paper 路径发生变化。本轮提交范围仅含实验库扩展、脚本、测试和 oral_upgrade 结果。提交前 git 状态详见 integrity_audit.json。",
    )
    output = "\n\n".join(s) + "\n"
    (OUT / "ORAL_UPGRADE_SUMMARY.md").write_text(output)
    print(output, end="")


if __name__ == "__main__":
    main()
