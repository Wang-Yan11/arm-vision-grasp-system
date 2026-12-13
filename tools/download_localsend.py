"""一键批量下载手机 LocalSend「通过链接分享」里的全部照片/视频（彻底告别在浏览器里一张张点下载！）。

使用方式：
  python tools/download_localsend.py http://172.19.251.86:53317

运行后在手机 LocalSend 页面点一次【接受】（或把「自动接受」开关打开），脚本会自动把全部原图/视频一次性拉进：
  - 照片 -> data/real_desk/raw_images/
  - 视频 -> data/real_desk/raw_videos/
"""

from __future__ import annotations

import argparse
import json
import re
import urllib.parse
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
VIDEO_EXTS = {".mp4", ".mov", ".avi", ".mkv", ".webm"}


def download_from_localsend(base_url: str, img_dir: Path, vid_dir: Path, pin: str = "") -> None:
    base = base_url.rstrip("/")
    prep_url = f"{base}/api/localsend/v2/prepare-download"
    if pin:
        prep_url += f"?pin={urllib.parse.quote(pin)}"

    print(f"📡 正在向手机 {base} 请求文件清单...")
    print("📱 请看手机 LocalSend 屏幕：点一下【接受】（或直接打开「自动接受」开关），等待最多 120 秒...")

    req = urllib.request.Request(prep_url, data=b"", method="POST")
    with urllib.request.urlopen(req, timeout=120) as resp:
        data = json.loads(resp.read().decode("utf-8"))

    session_id = data["sessionId"]
    files: dict[str, dict] = data.get("files", {})
    total = len(files)
    if total == 0:
        print("⚠️ 手机端没有分享任何文件！")
        return

    img_dir.mkdir(parents=True, exist_ok=True)
    vid_dir.mkdir(parents=True, exist_ok=True)
    print(f"✅ 手机已同意！共检测到 {total} 个文件，开始一键原图批量下载...\n")

    img_count, vid_count = 0, 0
    for idx, (file_id, meta) in enumerate(files.items(), start=1):
        raw_name = str(meta.get("fileName", f"file_{idx:03d}.jpg"))
        safe_name = re.sub(r'[<>:"/\\|?*]', "_", raw_name)
        is_video = Path(safe_name).suffix.lower() in VIDEO_EXTS
        target_dir = vid_dir if is_video else img_dir
        dst = target_dir / safe_name

        if dst.exists() and dst.stat().st_size == int(meta.get("size", -1)):
            print(f"[{idx:3d}/{total}] 跳过已存在：{safe_name}")
        else:
            dl_url = (
                f"{base}/api/localsend/v2/download"
                f"?sessionId={urllib.parse.quote(session_id)}&fileId={urllib.parse.quote(file_id)}"
            )
            with urllib.request.urlopen(dl_url, timeout=60) as r_file:
                dst.write_bytes(r_file.read())
            size_kb = dst.stat().st_size / 1024.0
            print(f"[{idx:3d}/{total}] ✅ 已保存：{safe_name} ({size_kb:.1f} KB)")

        if is_video:
            vid_count += 1
        else:
            img_count += 1

    print("\n🎉 全部批量下载完成！")
    print(f"   📸 照片 ({img_count} 张) -> {img_dir}")
    if vid_count > 0:
        print(f"   🎬 视频 ({vid_count} 段) -> {vid_dir}")


def main() -> None:
    parser = argparse.ArgumentParser(description="LocalSend 网页分享一键批量原图下载器")
    parser.add_argument("url", help="手机 LocalSend 显示的网址，例如 http://172.19.251.86:53317")
    parser.add_argument("--pin", type=str, default="", help="如果手机设置了 PIN 码在这里填")
    parser.add_argument("--img-dir", type=str, default=str(ROOT / "data" / "real_desk" / "raw_images"))
    parser.add_argument("--vid-dir", type=str, default=str(ROOT / "data" / "real_desk" / "raw_videos"))
    args = parser.parse_args()
    download_from_localsend(args.url, Path(args.img_dir), Path(args.vid_dir), pin=args.pin)


if __name__ == "__main__":
    main()
