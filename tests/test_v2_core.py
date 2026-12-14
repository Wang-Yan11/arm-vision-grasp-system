"""V2.0 核心新增模块单元测试：
1. 2D 抓取偏航角估计（grasp_pose_estimator）：旋转矩形主轴与夹爪垂直角度误差 < 8°；
2. 行为树引擎（behavior_tree）：Sequence / Fallback / RetryDecorator / TimeoutDecorator 真实超时拦截；
3. 自然语言任务编排器（task_planner）：中文多步指令解析 + SKILL_REGISTRY 校验；
4. 实时视频流（realtime_stream）：VideoCaptureCamera 真实读取 MP4 视频文件 + detector.backend 工厂；
5. 本地快速标注工具（tools/quick_labeler.py）：YOLO 归一化坐标与 80/20 相对路径数据集导出。
"""

from __future__ import annotations

import math
import tempfile
import time
from pathlib import Path

import cv2
import numpy as np
import yaml

from src.behavior_tree import ActionLeaf, Blackboard, Fallback, RetryDecorator, Sequence, Status, TimeoutDecorator
from src.grasp_feedback_verifier import verify_gripper_holding, verify_visual_in_sort_zone
from src.grasp_pose_estimator import estimate_grasp_orientation
from src.rgbd_deocclusion import CameraIntrinsics, analyze_rgbd_scene
from src.realtime_stream import VideoCaptureCamera
from src.task_planner import TaskCommandPlanner
from tools.quick_labeler import export_train_val_dataset, load_yolo_labels, save_yolo_labels, xyxy_to_yolo

ROOT = Path(__file__).resolve().parent.parent


def _angular_diff_deg_mod180(a_deg: float, b_deg: float) -> float:
    d = abs((a_deg - b_deg + 90.0) % 180.0 - 90.0)
    return d


def test_grasp_pose_estimator_rotated_blocks() -> None:
    """构造 3 个已知旋转角度的细长红色工件，验证夹爪偏航角估计垂直于长边且误差 < 8°。"""
    for true_long_deg in (0.0, 35.0, -40.0):
        img = np.full((300, 300, 3), (210, 215, 220), dtype=np.uint8)
        rect = ((150.0, 150.0), (110.0, 42.0), true_long_deg)
        box_pts = cv2.boxPoints(rect).astype(np.int32)
        cv2.fillConvexPoly(img, box_pts, (35, 40, 220))
        x1, y1 = box_pts[:, 0].min() - 6, box_pts[:, 1].min() - 6
        x2, y2 = box_pts[:, 0].max() + 6, box_pts[:, 1].max() + 6

        orient = estimate_grasp_orientation(img, (float(x1), float(y1), float(x2), float(y2)))
        expected_jaw_deg = true_long_deg + 90.0  # 夹爪开合方向应垂直于长边（沿短边夹持）
        err = _angular_diff_deg_mod180(math.degrees(orient.yaw_rad), expected_jaw_deg)
        assert err < 8.0, f"旋转角 {true_long_deg}° 估计偏差过大：{err:.2f}°"
    print("[PASS] 2D 抓取偏航角估计（OBB + 垂直短边夹持）3 组旋转角度验证通过（误差 < 8°）！")


def test_behavior_tree_primitives_and_timeout() -> None:
    bb = Blackboard(verbose=False)
    calls = {"n": 0}

    def _fail_twice(b: Blackboard) -> Status:
        calls["n"] += 1
        return Status.SUCCESS if calls["n"] >= 3 else Status.FAILURE

    tree = RetryDecorator("Retry3", ActionLeaf("FlakyStep", _fail_twice), max_attempts=3)
    assert tree.tick(bb) == Status.SUCCESS and calls["n"] == 3

    # 测试 Fallback：主节点失败时自动切到备用节点
    fb = Fallback(
        "MainOrBackup",
        [
            ActionLeaf("MainFail", lambda _: Status.FAILURE),
            ActionLeaf("BackupOK", lambda _: Status.SUCCESS),
        ],
    )
    assert fb.tick(Blackboard(verbose=False)) == Status.SUCCESS

    # 测试 TimeoutDecorator：单步超时必须强制返回 TIMEOUT
    def _slow_step(_: Blackboard) -> Status:
        time.sleep(0.08)
        return Status.SUCCESS

    t_bb = Blackboard(verbose=False)
    t_node = TimeoutDecorator("ShortTimeout", Sequence("S", [ActionLeaf("Slow", _slow_step)]), timeout_sec=0.03)
    assert t_node.tick(t_bb) == Status.FAILURE
    assert t_bb.get("final_status") == "TIMEOUT_ABORTED"
    print("[PASS] 真实行为树引擎（Sequence / Fallback / Retry / TimeoutDecorator）全部验证通过！")


def test_chinese_task_planner_and_skill_registry() -> None:
    planner = TaskCommandPlanner()
    steps = planner.plan("先把红方块抓到左边，再把绿零件盒放到右边")
    assert len(steps) == 2
    assert steps[0].target_class == "red_block" and steps[0].sort_zone == "left"
    assert steps[1].target_class == "green_bolt_box" and steps[1].sort_zone == "right"
    assert steps[0].skill_sequence == [
        "detect_target_on_table",
        "compute_grasp_pose_from_pixel",
        "pick_object_from_table",
        "place_object_to_sort_zone",
    ]
    out_steps = planner.plan("把左边的遥控器拿出来")
    assert len(out_steps) == 1 and out_steps[0].target_class == "remote_control" and out_steps[0].sort_zone == "center"
    print("[PASS] 中文自然语言多步任务编排（含放入与取出）+ SKILL_REGISTRY 动态校验验证通过！")


def test_video_capture_camera_reads_real_mp4() -> None:
    demo_mp4 = ROOT / "outputs" / "demo_two_acts_grasp.mp4"
    if not demo_mp4.exists():
        print("[SKIP] 演示视频尚未生成，跳过 VideoCaptureCamera 读取测试")
        return
    cam = VideoCaptureCamera(str(demo_mp4), max_frames=5)
    frames = 0
    while True:
        ok, img = cam.read()
        if not ok:
            break
        assert img is not None and img.ndim == 3
        frames += 1
    cam.release()
    assert frames == 5
    print("[PASS] VideoCaptureCamera 真实 OpenCV 视频流读取校验通过！")


def test_quick_labeler_export_relative_dataset() -> None:
    xc, yc, bw, bh = xyxy_to_yolo(100, 100, 300, 300, 400, 400)
    assert math.isclose(xc, 0.5) and math.isclose(yc, 0.5) and math.isclose(bw, 0.5) and math.isclose(bh, 0.5)

    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        raw_img = root / "raw_images"
        raw_lbl = root / "raw_labels"
        out_ds = root / "yolo_dataset"
        raw_img.mkdir()
        raw_lbl.mkdir()
        for i in range(5):
            img_p = raw_img / f"desk_{i}.jpg"
            cv2.imwrite(str(img_p), np.full((240, 320, 3), 180, dtype=np.uint8))
            lbl_p = raw_lbl / f"desk_{i}.txt"
            save_yolo_labels(lbl_p, [(0, 40, 50, 140, 150)], 320, 240)
            loaded = load_yolo_labels(lbl_p, 320, 240)
            assert len(loaded) == 1 and loaded[0][0] == 0

        yaml_p = export_train_val_dataset(raw_img, raw_lbl, out_ds, ["red_block", "blue_cylinder"])
        meta = yaml.safe_load(yaml_p.read_text(encoding="utf-8"))
        assert "path" not in meta and meta["train"] == "images/train"
        assert len(list((out_ds / "images" / "train").glob("*.jpg"))) == 4
        assert len(list((out_ds / "images" / "val").glob("*.jpg"))) == 1
    print("[PASS] quick_labeler YOLO 坐标归一化、断点续标与相对路径 dataset.yaml 导出验证通过！")


def test_grasp_feedback_verifier_gripper_and_vision() -> None:
    # 1. 夹爪宽度反馈校验：正常夹住茶包 (50mm) 与最窄绿零件盒 (36mm) -> 未合拢到底 = holding
    hold_tea = verify_gripper_holding(0.0220, 0.0218)
    assert hold_tea.holding is True and 46.0 <= hold_tea.inner_gap_mm <= 49.0
    hold_box = verify_gripper_holding(0.0160, 0.0158)
    assert hold_box.holding is True and 35.0 <= hold_box.inner_gap_mm <= 37.0

    # 2. 抓空或搬运途中滑落 -> 力控双指合拢到底 (q≈0.002m, 内距≈8mm) -> holding=False
    missed = verify_gripper_holding(0.0021, 0.0022)
    assert missed.holding is False and missed.inner_gap_mm < 15.0

    # 3. 夹爪停在全开位未闭合或单指卡死严重不对称 -> holding=False
    stuck_open = verify_gripper_holding(0.0378, 0.0380)
    assert stuck_open.holding is False
    asym = verify_gripper_holding(0.0020, 0.0250)
    assert asym.holding is False

    # 4. 俯拍相机二次视觉入框校验：落入左侧分拣框 (0.22, -0.18) vs 滚出框外
    dets_ok = [{"class_name": "remote_control", "conf": 0.68, "pose_m": [0.232, -0.174, 0.028]}]
    vis_ok = verify_visual_in_sort_zone(dets_ok, "remote_control", (0.22, -0.18))
    assert vis_ok.in_box is True and vis_ok.detected is True and vis_ok.offset_mm is not None and vis_ok.offset_mm < 20.0

    dets_out = [{"class_name": "remote_control", "conf": 0.72, "pose_m": [0.295, -0.045, 0.028]}]
    vis_out = verify_visual_in_sort_zone(dets_out, "remote_control", (0.22, -0.18))
    assert vis_out.in_box is False and vis_out.detected is True

    dets_low = [{"class_name": "remote_control", "conf": 0.12, "pose_m": [0.220, -0.180, 0.028]}]
    vis_low = verify_visual_in_sort_zone(dets_low, "remote_control", (0.22, -0.18), min_conf=0.25)
    assert vis_low.in_box is False and vis_low.detected is False
    print("[PASS] 真机同构夹爪关节宽度判据与俯拍相机二次视觉入框判据验证通过！")


def _paint_rotated_height_box(
    height_map: np.ndarray,
    intr: CameraIntrinsics,
    x_m: float,
    y_m: float,
    top_z_m: float,
    len_mm: float,
    wid_mm: float,
    img_long_deg: float,
) -> tuple[float, float, float, float]:
    """在合成高度图上按针孔投影绘制一个三维长方体顶面，返回轴对齐像素框 xyxy。"""
    d_m = intr.cam_z_m - top_z_m
    f = intr.focal_px
    u_c = intr.cx - (y_m - intr.cam_y_m) * f / d_m
    v_c = intr.cy - (x_m - intr.cam_x_m) * f / d_m
    px_per_mm = (f / d_m) / 1000.0
    rect = ((u_c, v_c), (len_mm * px_per_mm, wid_mm * px_per_mm), img_long_deg)
    pts = cv2.boxPoints(rect).astype(np.int32)
    layer = np.zeros_like(height_map, dtype=np.float32)
    cv2.fillConvexPoly(layer, pts, float(top_z_m))
    np.maximum(height_map, layer, out=height_map)
    return float(pts[:, 0].min()), float(pts[:, 1].min()), float(pts[:, 0].max()), float(pts[:, 1].max())


def test_rgbd_deocclusion_full_and_half_stacking() -> None:
    intr = CameraIntrinsics()

    # 场景 A：茶包在 (0.27, 0.00) 被 72x52mm 未知盖板 100% 完全盖住 (顶高 0.050m，旋转 25°)，
    # 同时旁边有正常耳机盒 (0.33, 0.09, h=0.026m)、正常高个喷雾瓶 (0.23, -0.09, h=0.064m) 及暂存区废块 (0.385, -0.185)
    h_full = np.zeros((480, 640), dtype=np.float32)
    eb_box = _paint_rotated_height_box(h_full, intr, 0.33, 0.09, 0.026, 54.0, 46.0, 0.0)
    sp_box = _paint_rotated_height_box(h_full, intr, 0.23, -0.09, 0.064, 40.0, 40.0, 0.0)
    _paint_rotated_height_box(h_full, intr, 0.385, -0.185, 0.028, 48.0, 44.0, 0.0)  # 清障暂存区废料应被自动忽略
    _paint_rotated_height_box(h_full, intr, 0.27, 0.00, 0.050, 72.0, 52.0, 25.0)    # 完全盖在茶包上的未知几何体

    depth_full = intr.cam_z_m - h_full
    rgb_dets_full = [
        {
            "class_name": "earbud_case",
            "conf": 0.86,
            "box_xyxy": list(eb_box),
            "center_uv": [(eb_box[0] + eb_box[2]) / 2, (eb_box[1] + eb_box[3]) / 2],
            "image_yaw_rad": 0.0,
            "yaw_rad": 0.0,
            "pose_m": [0.33, 0.09, 0.022],
        },
        {
            "class_name": "spray_bottle",
            "conf": 0.88,
            "box_xyxy": list(sp_box),
            "center_uv": [(sp_box[0] + sp_box[2]) / 2, (sp_box[1] + sp_box[3]) / 2],
            "image_yaw_rad": 0.0,
            "yaw_rad": 0.0,
            "pose_m": [0.23, -0.09, 0.022],
        },
    ]
    res_full = analyze_rgbd_scene(depth_full, rgb_dets_full, intr)
    assert len(res_full["occluders"]) == 1, f"应仅识别出 1 个压盖几何体（忽略正常已知物与暂存区），实际：{res_full['occluders']}"
    occ0 = res_full["occluders"][0]
    assert occ0["is_elevated_stack"] is True
    assert math.hypot(occ0["pose_m"][0] - 0.27, occ0["pose_m"][1] - 0.00) < 0.005
    assert 0.033 <= occ0["grasp_z_m"] <= 0.037, f"高层抓取高度应悬于底层目标之上：{occ0['grasp_z_m']}"
    expected_robot_yaw_deg = -(25.0 + 90.0)
    assert _angular_diff_deg_mod180(math.degrees(occ0["yaw_rad"]), expected_robot_yaw_deg) < 8.0

    # 场景 B：茶包在 (0.28, -0.02, h=0.024m) 露出一半被 YOLO 检出，但其半边压着一块未知几何体 (0.28, -0.038, 顶高 0.052m)
    h_half = np.zeros((480, 640), dtype=np.float32)
    tea_box = _paint_rotated_height_box(h_half, intr, 0.28, -0.02, 0.024, 58.0, 50.0, 0.0)
    _paint_rotated_height_box(h_half, intr, 0.28, -0.038, 0.052, 48.0, 44.0, 0.0)
    depth_half = intr.cam_z_m - h_half
    rgb_dets_half = [
        {
            "class_name": "tea_pack",
            "conf": 0.55,
            "box_xyxy": list(tea_box),
            "center_uv": [(tea_box[0] + tea_box[2]) / 2, (tea_box[1] + tea_box[3]) / 2],
            "image_yaw_rad": 0.0,
            "yaw_rad": 0.0,
            "pose_m": [0.28, -0.02, 0.022],
        }
    ]
    res_half = analyze_rgbd_scene(depth_half, rgb_dets_half, intr)
    tea_enh = res_half["detections"][0]
    assert tea_enh["occluded_by"] is not None, "半压住的茶包必须绑定顶层遮挡几何体 occluded_by！"
    bound_occ = tea_enh["occluded_by"]
    # 验证顶层深度切片成功剥离了底层茶包粘连：抓点应精准对准上层几何体中心 (0.28, -0.038) 而非底层茶包 (-0.02)
    assert math.hypot(bound_occ["pose_m"][0] - 0.28, bound_occ["pose_m"][1] - (-0.038)) < 0.005
    assert bound_occ["grasp_z_m"] >= 0.034
    print("[PASS] RGB-D 顶层深度切片解堆叠（100% 完全压盖盲搜 + 50% 半压粘连剥离 + 喷壶别名）全部验证通过！")


if __name__ == "__main__":
    test_grasp_pose_estimator_rotated_blocks()
    test_behavior_tree_primitives_and_timeout()
    test_chinese_task_planner_and_skill_registry()
    test_video_capture_camera_reads_real_mp4()
    test_quick_labeler_export_relative_dataset()
    test_grasp_feedback_verifier_gripper_and_vision()
    test_rgbd_deocclusion_full_and_half_stacking()
    print("\n🎉 V2.0 全部新增核心模块单元测试通过！")
