"""一键将用户实拍空白书桌照片应用为 Gazebo 3D 工作台桌面贴图。

使用方式：
  python tools/apply_desk_texture.py --photo data/real_desk/blank_desk.jpg
"""

from __future__ import annotations

import argparse
from pathlib import Path

import cv2

ROOT = Path(__file__).resolve().parent.parent
TARGET_TEXTURE = ROOT / "ros2_ws" / "src" / "arm_vision_grasp_ros2" / "worlds" / "textures" / "desk_surface.png"


def apply_desk_texture(photo_path: Path, output_path: Path = TARGET_TEXTURE, size: int = 1024) -> Path:
    if not photo_path.exists():
        raise FileNotFoundError(f"找不到桌面照片：{photo_path}")
    img = cv2.imread(str(photo_path))
    if img is None:
        raise RuntimeError(f"无法解码图片文件：{photo_path}")

    # 居中裁剪最大正方形，避免桌面纹理拉伸变形
    h, w = img.shape[:2]
    side = min(h, w)
    y0 = (h - side) // 2
    x0 = (w - side) // 2
    cropped = img[y0 : y0 + side, x0 : x0 + side]
    resized = cv2.resize(cropped, (size, size), interpolation=cv2.INTER_AREA)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(output_path), resized)
    return output_path


def main() -> None:
    parser = argparse.ArgumentParser(description="将实拍桌面照片应用到 Gazebo 3D 实验桌贴图")
    parser.add_argument("--photo", type=str, required=True, help="手机实拍的空白桌面照片路径 (.jpg/.png)")
    parser.add_argument("--size", type=int, default=1024, help="输出正方形贴图边长（默认 1024）")
    args = parser.parse_args()
    out = apply_desk_texture(Path(args.photo), size=args.size)
    print(f"✅ 已将实拍桌面照片转换为 Gazebo 贴图：{out}")
    print("   重新启动 Gazebo 仿真（若未用 --symlink-install 则先 colcon build）即可看到你的真实书桌表面！")


if __name__ == "__main__":
    main()
