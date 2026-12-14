"""V2.0 真实 Gazebo Harmonic 3D 物理抓取多轮随机 Benchmark 独立评测裁判节点。

零脚本造假、被测控制链路与评测裁判完全物理隔离：
1. 每轮自动调用 `spawn_random_scene --reset --seed <k>` 在真实木纹桌面随机刷新 4 类 3D 工件位姿；
2. 通过真实 ROS 2 Action `/grasp/pick_and_place` 驱动零真值依赖的 6-DOF 机械臂控制节点（仅靠夹爪关节宽度 + 俯拍相机闭环）；
3. 仅在本评测脚本中订阅 Gazebo `/model/<target>/pose` 作为独立第三方物理裁判，实时记录每轮真实峰值抬升高度 (`z >= 0.080m`) 与最终分拣落点误差 (mm)；
4. 自动输出客观统计报告 `outputs/v2_gazebo_physics_benchmark.json`！
"""

from __future__ import annotations

import argparse
import json
import math
import subprocess
import time
from collections import Counter
from pathlib import Path

import rclpy
from geometry_msgs.msg import Pose
from rclpy.action import ActionClient
from rclpy.node import Node

from arm_vision_grasp_interfaces.action import PickAndPlace

from .path_utils import ensure_project_on_path

SIM_OBJECTS = ("red_block", "blue_cylinder", "green_bolt_box", "yellow_cap")
REAL_DESK_OBJECTS = ("tea_pack", "earbud_case", "spray_bottle", "remote_control")
SORT_ZONES_XY = {"left": (0.22, -0.18), "right": (0.22, 0.18)}


class GazeboPhysicsBenchmarkNode(Node):
    def __init__(self, project_root: str, mode: str = "sim") -> None:
        super().__init__("gazebo_physics_benchmark_node")
        self.root = ensure_project_on_path(project_root)
        self.mode = mode
        self.objects = REAL_DESK_OBJECTS if mode == "real_desk" else SIM_OBJECTS
        self.client = ActionClient(self, PickAndPlace, "/grasp/pick_and_place")
        self.poses: dict[str, tuple[float, float, float]] = {}
        self.episode_peak_z: dict[str, float] = {}

        for name in self.objects:
            self.create_subscription(
                Pose,
                f"/model/{name}/pose",
                lambda msg, n=name: self._on_pose(n, msg),
                10,
            )

    def _on_pose(self, name: str, msg: Pose) -> None:
        px, py, pz = float(msg.position.x), float(msg.position.y), float(msg.position.z)
        self.poses[name] = (px, py, pz)
        if pz > self.episode_peak_z.get(name, 0.0):
            self.episode_peak_z[name] = pz

    def _spin_sleep(self, sec: float) -> None:
        end = time.monotonic() + sec
        while time.monotonic() < end:
            rclpy.spin_once(self, timeout_sec=0.05)

    def run_episodes(self, total_episodes: int = 12, start_seed: int = 100) -> dict:
        if not self.client.wait_for_server(timeout_sec=10.0):
            raise RuntimeError("未连接到 /grasp/pick_and_place，请先启动 gazebo_grasp_sim.launch.py！")

        print(f"🏁 启动 V2.0 真实 Gazebo 3D 物理随机 Benchmark（mode={self.mode}, 共 {total_episodes} 轮）...")
        records = []

        for ep in range(1, total_episodes + 1):
            target = self.objects[(ep - 1) % len(self.objects)]
            zone = "left" if ep % 2 == 1 else "right"
            sx, sy = SORT_ZONES_XY[zone]
            seed = start_seed + ep

            print(f"\n================ [Episode {ep:02d}/{total_episodes}] mode={self.mode} seed={seed} | 目标={target} -> {zone} ================")
            subprocess.run(
                [
                    "ros2",
                    "run",
                    "arm_vision_grasp_ros2",
                    "spawn_random_scene",
                    "--mode",
                    self.mode,
                    "--reset",
                    "--seed",
                    str(seed),
                ],
                check=False,
            )
            self._spin_sleep(1.5)  # 等待刚体落地静止并刷新 6 Hz 俯拍视觉
            self.episode_peak_z[target] = 0.0  # 重置本轮独立物理裁判观测到的峰值抬升高度

            t0 = time.monotonic()
            goal = PickAndPlace.Goal()
            goal.target_class = target
            goal.sort_zone = zone
            send_fut = self.client.send_goal_async(
                goal,
                feedback_callback=lambda fb: print(
                    f"   [{fb.feedback.stage:11s} {fb.feedback.progress_pct:4.0f}%] {fb.feedback.detail}"
                ),
            )
            rclpy.spin_until_future_complete(self, send_fut, timeout_sec=10.0)
            gh = send_fut.result()
            if not gh or not gh.accepted:
                records.append({"episode": ep, "target": target, "zone": zone, "status": "REJECTED", "physically_placed": False})
                continue

            res_fut = gh.get_result_async()
            rclpy.spin_until_future_complete(self, res_fut, timeout_sec=65.0)
            elapsed_s = round(time.monotonic() - t0, 2)
            res = res_fut.result().result

            self._spin_sleep(0.6)
            final_xyz = self.poses.get(target, (0.0, 0.0, 0.0))
            true_lifted_z = float(self.episode_peak_z.get(target, final_xyz[2]))
            place_err_mm = round(math.hypot(final_xyz[0] - sx, final_xyz[1] - sy) * 1000.0, 1)
            physically_placed = bool(res.success and true_lifted_z >= 0.080 and place_err_mm <= 95.0)

            rec = {
                "episode": ep,
                "seed": seed,
                "target": target,
                "sort_zone": zone,
                "status_code": res.status_code,
                "attempts_used": int(res.attempts_used),
                "lifted_height_m": round(true_lifted_z, 4),
                "final_xyz_m": [round(v, 4) for v in final_xyz],
                "placement_error_mm": place_err_mm,
                "physically_placed": physically_placed,
                "elapsed_s": elapsed_s,
            }
            records.append(rec)
            icon = "✅" if physically_placed else "⚠️"
            print(
                f"{icon} [Ep {ep:02d} 结果] status={res.status_code} | 抬升={rec['lifted_height_m']:.3f}m | "
                f"落点误差={place_err_mm:.1f}mm | 耗时={elapsed_s}s"
            )

        n = len(records)
        first_try_ok = sum(1 for r in records if r["physically_placed"] and r["attempts_used"] == 1)
        recovered_ok = sum(1 for r in records if r["physically_placed"] and r["attempts_used"] > 1)
        total_ok = first_try_ok + recovered_ok
        placed_errs = [r["placement_error_mm"] for r in records if r["physically_placed"]]
        per_obj = {}
        for obj in self.objects:
            sub = [r for r in records if r["target"] == obj]
            if sub:
                per_obj[obj] = {
                    "trials": len(sub),
                    "successes": sum(1 for r in sub if r["physically_placed"]),
                    "success_rate_pct": round(sum(1 for r in sub if r["physically_placed"]) / len(sub) * 100.0, 1),
                }

        summary = {
            "benchmark_mode": f"V2.0_Gazebo_Harmonic_3D_Real_Physics_{self.mode}",
            "total_episodes": n,
            "first_try_success_count": first_try_ok,
            "recovered_success_count": recovered_ok,
            "total_physical_success_count": total_ok,
            "first_try_success_rate_pct": round(first_try_ok / max(n, 1) * 100.0, 1),
            "total_physical_success_rate_pct": round(total_ok / max(n, 1) * 100.0, 1),
            "mean_placement_error_mm": round(sum(placed_errs) / len(placed_errs), 1) if placed_errs else 0.0,
            "status_breakdown": dict(Counter(r["status_code"] for r in records)),
            "per_object_success": per_obj,
            "episodes": records,
        }

        out_path = self.root / "outputs" / "v2_gazebo_physics_benchmark.json"
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
        print("\n" + "=" * 72)
        print(f"🎉 V2.0 Gazebo 3D 真实物理 Benchmark 完成！报告已保存：{out_path}")
        print(
            f"   总轮次={n} | 首次成功={first_try_ok} ({summary['first_try_success_rate_pct']}%) | "
            f"自救补抓成功={recovered_ok} | 总物理成功率={summary['total_physical_success_rate_pct']}% | "
            f"平均分拣落点误差={summary['mean_placement_error_mm']} mm"
        )
        print("=" * 72)
        return summary


def main(args=None) -> None:
    parser = argparse.ArgumentParser(description="Gazebo Harmonic 3D 真实物理抓取随机 Benchmark")
    parser.add_argument("--mode", choices=["sim", "real_desk"], default="sim", help="与 gazebo_grasp_sim.launch.py 的 scene_mode 保持一致")
    parser.add_argument("--episodes", type=int, default=12, help="评测总轮次（默认 12 轮，覆盖 4 类工件各 3 轮）")
    parser.add_argument("--seed", type=int, default=100, help="随机起始种子")
    parser.add_argument("--project-root", type=str, default="")
    parsed, _ = parser.parse_known_args()

    rclpy.init(args=args)
    node = GazeboPhysicsBenchmarkNode(parsed.project_root, mode=parsed.mode)
    try:
        node.run_episodes(total_episodes=parsed.episodes, start_seed=parsed.seed)
    finally:
        node.destroy_node()
        rclpy.shutdown()
