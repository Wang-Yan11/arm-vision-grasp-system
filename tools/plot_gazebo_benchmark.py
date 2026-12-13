"""将 Gazebo 3D 真实物理抓取 Benchmark JSON 生成高清 3 联交付验收图。"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "Arial Unicode MS"]
plt.rcParams["axes.unicode_minus"] = False

ROOT = Path(__file__).resolve().parent.parent


def plot_gazebo_physics_report(
    json_path: Path = ROOT / "outputs" / "v2_gazebo_physics_benchmark.json",
    out_png: Path = ROOT / "outputs" / "v2_gazebo_physics_report.png",
) -> Path:
    data = json.loads(json_path.read_text(encoding="utf-8"))
    eps = data["episodes"]

    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(16.0, 5.4), dpi=180, gridspec_kw={"width_ratios": [1.0, 1.15, 1.4]})
    fig.patch.set_facecolor("#F8FAFC")

    # 1. Overall rates
    ax1.set_facecolor("#FFFFFF")
    lift_ok = sum(1 for e in eps if e["lifted_height_m"] >= 0.080)
    lift_pct = round(lift_ok / len(eps) * 100.0, 1)
    labels1 = ["首次物理\n放稳成功率", "含行为树自救\n总放稳成功率", "物理成功\n抓起离桌率"]
    vals1 = [data["first_try_success_rate_pct"], data["total_physical_success_rate_pct"], lift_pct]
    cols1 = ["#64748B", "#059669", "#2563EB"]
    bars1 = ax1.bar(labels1, vals1, color=cols1, width=0.50)
    for b in bars1:
        h = b.get_height()
        ax1.text(b.get_x() + b.get_width() / 2, h + 2.0, f"{h:.1f}%", ha="center", va="bottom", fontsize=10, fontweight="bold")
    ax1.set_ylim(0, 114)
    ax1.set_ylabel("比例 (%)")
    ax1.set_title("① Gazebo 3D 物理总体成功率", fontsize=11, fontweight="bold", pad=8)
    ax1.grid(True, axis="y", linestyle="--", alpha=0.35)

    # 2. Per-object physical success
    ax2.set_facecolor("#FFFFFF")
    obj_map = [
        ("red_block", "红方块\n44×44mm"),
        ("yellow_cap", "黄瓶盖\nØ42×32mm"),
        ("blue_cylinder", "蓝圆柱\nØ44×48mm"),
        ("green_bolt_box", "绿零件盒\n56×36mm"),
    ]
    x2 = np.arange(len(obj_map))
    v2 = [data["per_object_success"][k]["success_rate_pct"] for k, _ in obj_map]
    c2 = ["#EF4444", "#EAB308", "#3B82F6", "#10B981"]
    bars2 = ax2.bar(x2, v2, color=c2, width=0.52)
    for b, (k, _) in zip(bars2, obj_map):
        h = b.get_height()
        sub = data["per_object_success"][k]
        ax2.text(
            b.get_x() + b.get_width() / 2,
            h + 2.0,
            f"{sub['successes']}/{sub['trials']}\n({h:.0f}%)",
            ha="center",
            va="bottom",
            fontsize=8.8,
            fontweight="bold",
        )
    ax2.set_xticks(x2)
    ax2.set_xticklabels([lbl for _, lbl in obj_map], fontsize=8.8)
    ax2.set_ylim(0, 124)
    ax2.set_ylabel("物理放置成功率 (%)")
    ax2.set_title("② 按工件几何拆解（真实暴露长条盒偏航敏感度）", fontsize=10.5, fontweight="bold", pad=8)
    ax2.grid(True, axis="y", linestyle="--", alpha=0.35)

    # 3. Episode-by-episode lifted height (cm)
    ax3.set_facecolor("#FFFFFF")
    ep_ids = [e["episode"] for e in eps]
    lift_cm = [e["lifted_height_m"] * 100.0 for e in eps]
    bar_cols = []
    for e in eps:
        if e["status_code"] == "SUCCESS_WITH_RECOVERY":
            bar_cols.append("#8B5CF6")
        elif e["physically_placed"]:
            bar_cols.append("#059669")
        elif e["lifted_height_m"] >= 0.08:
            bar_cols.append("#F59E0B")
        else:
            bar_cols.append("#DC2626")
    bars3 = ax3.bar(ep_ids, lift_cm, color=bar_cols, width=0.62)
    ax3.axhline(8.0, color="#DC2626", linestyle="--", lw=1.4, label="物理抓起判定红线 (8.0 cm)")
    for b, e in zip(bars3, eps):
        tag = (
            "第2次自救"
            if e["status_code"] == "SUCCESS_WITH_RECOVERY"
            else ("放后滚偏" if (not e["physically_placed"] and e["lifted_height_m"] >= 0.08) else "")
        )
        if tag:
            ax3.text(
                b.get_x() + b.get_width() / 2,
                b.get_height() + 0.5,
                tag,
                ha="center",
                va="bottom",
                fontsize=7.8,
                fontweight="bold",
                color="#0F172A",
            )
    ax3.set_xticks(ep_ids)
    ax3.set_ylim(0, 22)
    ax3.set_xlabel("随机测试轮次 Episode (seed 101~112)")
    ax3.set_ylabel("实测物理抬升高度 (cm)")
    ax3.set_title("③ 逐轮物理抬升高度（绿=一次成 / 紫=自救成 / 橙=滚偏 / 红=安全升级）", fontsize=9.5, fontweight="bold", pad=8)
    ax3.grid(True, axis="y", linestyle="--", alpha=0.35)
    ax3.legend(loc="upper right", fontsize=8.2)

    fig.suptitle(
        f"V2.0 Gazebo Harmonic 3D 真实物理随机抓取验收报告（{len(eps)} 轮 | 总成功率 {data['total_physical_success_rate_pct']}% | 物理抓起率 {lift_pct}% | 平均落点误差 {data['mean_placement_error_mm']} mm）",
        fontsize=12.4,
        fontweight="bold",
        color="#0F172A",
        y=0.98,
    )
    plt.tight_layout(rect=[0, 0, 1, 0.92])
    out_png.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(out_png, dpi=180, facecolor=fig.get_facecolor())
    plt.close(fig)
    print(f"✅ Gazebo 3D 物理验收图表已保存：{out_png}")
    return out_png


if __name__ == "__main__":
    plot_gazebo_physics_report()
