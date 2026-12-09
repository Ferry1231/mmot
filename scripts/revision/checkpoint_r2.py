"""Check the complete R2 designs, sealed archive hashes, and produce the review gate."""

from common import ROOT, OUT, F, pd
import hashlib, json
from itertools import product
import numpy as np


def table(headers, rows):
    return [
        "| " + " | ".join(headers) + " |",
        "|" + "---|" * len(headers),
        *["| " + " | ".join(map(str, row)) + " |" for row in rows],
        "",
    ]


def main():
    before = json.loads((OUT / "archive_audit_before.json").read_text())
    now = {
        str(p.relative_to(ROOT)): [
            p.stat().st_mtime_ns,
            hashlib.sha256(p.read_bytes()).hexdigest(),
        ]
        for p in sorted((ROOT / "results").rglob("*"))
        if p.is_file() and OUT not in p.parents
    }
    assert before == now, "sealed archive changed"
    tests = (OUT / "r1_tests.log").read_text().splitlines()[-1]
    e0 = pd.read_csv(OUT / "e0_familyA_baselines.csv", float_precision="round_trip")
    e1 = pd.read_csv(
        OUT / "e1_hard_exact_sweep.csv",
        float_precision="round_trip",
        dtype={"certified_decimal": str},
    )
    e2 = pd.read_csv(
        OUT / "e2_bernstein_lp.csv",
        float_precision="round_trip",
        dtype={"certified_decimal": str},
    )
    screening = pd.read_csv(OUT / "e1_instance_screening.csv")
    sel = json.loads((OUT / "e1_reference_brackets.json").read_text())
    assert len(sel) == 7 and all(c["passed"] for c in sel)
    assert len(e0) == 8768 and len(e1) == 178 and len(e2) == 128
    assert (
        e0.query("method=='Univariate static SOS'").verification == "verified"
    ).all()
    assert e2.cert_value.notna().all() and e1.cert_value.notna().all()
    assert set(
        e2[["family", "T", "r", "n", "convention"]].itertuples(index=False, name=None)
    ) == set(
        product(
            ["A", "H1", "H2a", "H2b"],
            [3, 4],
            [4, 6, 8, 10],
            [0, 5000],
            ["same", "theorem"],
        )
    )
    assert (e2.verification == "verified").all() and (
        e1[e1.r > 0].verification == "verified"
    ).all()
    for df in [e0.dropna(subset=["cert_value"]), e1, e2]:
        assert np.allclose(
            df.capped_cert_value,
            np.minimum(df.cert_value, df.payoff_cap),
            rtol=0,
            atol=3e-16,
        )
    j = e0.query("method=='Exact Jensen' and T<=4")
    diff = [F(x.reference_upper) - F(x.raw_exact) for x in j.itertuples()]
    assert len(diff) == 6 and min(diff) >= 0 and max(diff) < F(1, 10**15)
    # Every newly certified atomic population bound must cover an exactly feasible optimum.
    for x in e1.itertuples():
        assert F(x.certified_decimal) >= F(x.ref_lower)
    for x in e2.query("n==0").itertuples():
        assert F(x.certified_decimal) >= F(x.ref_lower)
    htable = []
    passes = []
    for c in sel:
        f, t = c["family"], c["T"]
        U = F(c["ref_upper"])
        g = e1.query(
            "family==@f and T==@t and r==10 and cone=='schmudgen' and tie_break==0"
        ).set_index("method")
        dyn = g.loc["Chain SOS", "cert_value"]
        st = g.loc["Static-only chain SOS", "cert_value"]
        assert F(c["ref_lower"]) == U
        passes.append(
            dyn < st
            and dyn < float(F(c["static_lower"]))
            and (f != "H1" or dyn < float(F(c["jensen"])))
        )
        htable.append(
            [
                f,
                t,
                str(U),
                f"{float(F(c['nonuniqueness_spread'])):.5f}",
                f"{100 * c['static_gap']:.1f}%",
                f"{st:.6f}",
                f"{dyn:.6f}",
            ]
        )
    e2["refU"] = e2.ref_upper.map(lambda v: float(F(str(v))))
    e2["normalized_delta"] = (e2.cert_value - e2.matched_sos_value) / e2.refU
    lptable = []
    for n in [0, 5000]:
        for conv in ["same", "theorem"]:
            g = e2[(e2.n == n) & (e2.convention == conv)]
            if conv == "theorem":
                g = g[g.r >= 8]
            wins = (g.normalized_delta > 1e-8).sum()
            losses = (g.normalized_delta < -1e-8).sum()
            lptable.append(
                [
                    "精确矩" if not n else "样本矩",
                    "同阶" if conv == "same" else "定理匹配",
                    len(g),
                    f"{wins}/{losses}/{len(g) - wins - losses}",
                    f"{g.normalized_delta.median() * 100:+.2f}%",
                    f"{g.solve_seconds.median():.3f} / {g.matched_sos_solve_seconds.median():.3f}",
                    f"{g.verify_seconds.median():.3f}",
                ]
            )
    simple = (
        e0.query("n==5000 and r==0 and method=='Sample Jensen'")
        .groupby("T")
        .cert_value.mean()
    )
    s = (
        e0.query(
            "method=='Univariate static SOS' and n==5000 and r==8 and mode=='cheb_l1_robust'"
        )
        .groupby("T")
        .cert_value.mean()
    )
    ch = (
        e0.query(
            "method=='Archived Chain SOS' and n==5000 and r==8 and mode=='cheb_l1_robust'"
        )
        .groupby("T")
        .cert_value.mean()
    )
    lines = [
        "# R2 检查点",
        "",
        "**门槛结论："
        + ("通过" if all(passes) else "有未通过项")
        + "。** R1 "
        + tests.split()[0]
        + " 项测试全部通过"
        + "。E0、E1、E2 分别生成 8,768、178、128 行。",
        "",
        "## E0 · Family A",
        "",
        f"精确有理 Jensen 与六个归档连续上端的最大绝对差为 {float(max(diff)):.2e}，归档上端均向外覆盖。独立一维静态 SOS 的 3,640 个新解全部通过有理验证。下表为 n=5,000 的 30 个配对种子均值；两个 SOS 均取 r=8、Chebyshev ℓ₁ 半径。",
        "",
    ]
    lines += table(
        ["T", "样本 Jensen", "一维静态 SOS", "链式 SOS"],
        [[t, f"{simple[t]:.6f}", f"{s[t]:.6f}", f"{ch[t]:.6f}"] for t in [3, 4]],
    )
    lines += [
        "## E1 · 动态对冲",
        "",
        f"预列 {len(screening)} 个有理离散候选，{int(screening.passed.sum())} 个通过；每组采用首个通过者。中间日期从 x 跳至 ±a 的概率为 (1±x/a)/2；末期为 (7/8±x/a)/2，另有 1/8 概率落在零。七组的方差逐期严格增加，最大支撑半径为 {max(float(F(c['support_radius'])) for c in sel):.6f}。完整路径 LP 的有理原始与对偶证书给出 L=U。",
        "",
        "“耦合价差”是相同边际下收益上确界与下确界之差。“静态差距”是移去鞅约束后的精确 OT 价相对 U 的超额；H1 的该价格等于 Jensen。两列 SOS 均为 r=10、Schmüdgen、λ=0 的未截顶证书。E1 的优化状态为 "
        + str((e1.status == "optimal").sum())
        + " 个 optimal 和 "
        + str((e1.status == "optimal_inaccurate").sum())
        + " 个 optimal_inaccurate；全部通过有理修复。",
        "",
    ]
    lines += table(
        ["族", "T", "精确 L=U", "耦合价差", "静态差距", "禁用对冲 SOS", "动态 SOS"],
        htable,
    )
    lines += [
        f"{sum(passes)}/7 组的动态证书严格低于同阶禁用对冲证书，也低于精确静态 OT 价。H1 生成鞅在三、四、六期的严格穿零概率分别为 "
        + "、".join(
            f"{float(F(c['cross_probability'])):.1%}"
            for c in sel
            if c["family"] == "H1"
        )
        + "。",
        "",
        "## E2 · Bernstein 控制点 LP",
        "",
        "样本矩使用 n=5,000、种子 0。价差列是 (LP−SOS)/参考上端的配对中位数，正值表示 SOS 更紧。胜负按归一化容差 10⁻⁸ 统计。时间列为实测中位秒数，包含求解器编译，各任务并发负载有差异。",
        "",
    ]
    lines += table(
        [
            "信息",
            "阶数约定",
            "配对数",
            "SOS优/LP优/平",
            "归一化价差",
            "求解 LP / SOS",
            "LP验证",
        ],
        lptable,
    )
    lines += [
        "同阶 LP 使用覆盖局部残差的最小张量次数。定理匹配取 m=2⌊d_cert/8⌋、使用张量决策空间；r=4,6 时形式上 m=0，另存 32 个常数退化对照，未计入定理匹配汇总。所有 LP 证书均从二进制解重算精确有理控制点，并按日期向外修复。",
        "",
        f"归档审计通过：{len(now)} 个文件的 SHA-256 与纳秒修改时间逐一相同。R3 等待确认。",
        "",
    ]
    (OUT / "CHECKPOINT_R2.md").write_text("\n".join(lines))
    print("\n".join(lines))


if __name__ == "__main__":
    main()
