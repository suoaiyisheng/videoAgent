"""
文件名: run_single_shot.py
作用: 对指定分镜单独重跑文生图或图生视频，强制覆盖已有文件。

用法:
    python run_single_shot.py <shot_id> [image|video|both]
    python run_single_shot.py 14 image
    python run_single_shot.py 14 both
"""

import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from dotenv import load_dotenv
load_dotenv(os.path.join(os.path.dirname(__file__), ".env"))

TASK_ID = "vid_rec_2026_03_29_f21a7740"


def main():
    shot_id = sys.argv[1].zfill(2) if len(sys.argv) > 1 else "14"
    mode = sys.argv[2] if len(sys.argv) > 2 else "image"  # image / video / both

    task_dir = os.path.join("output", TASK_ID)
    shots_dir = os.path.join(task_dir, "shots")

    prompts = {p["shot_id"]: p for p in json.load(open(os.path.join(task_dir, "prompts.json")))}
    anchors = json.load(open(os.path.join(task_dir, "identity_anchors.json")))

    if shot_id not in prompts:
        print(f"错误: shot_id {shot_id} 不在 prompts.json 中")
        sys.exit(1)

    from nodes.synthesis import _generate_image, _generate_video, _extract_subject_images

    ref_map = {a["id"]: a.get("ref_image_path", "") for a in anchors if a.get("id") and a.get("ref_image_path")}
    image_prompt = prompts[shot_id]["image_prompt"]
    video_prompt = prompts[shot_id]["video_prompt"]
    subject_images = _extract_subject_images(image_prompt, ref_map)

    ref_path = os.path.join(shots_dir, f"shot_{shot_id}_ref.png")
    out_path = os.path.join(shots_dir, f"shot_{shot_id}_output.mp4")

    print(f"[shot {shot_id}] 参考图注入: {[os.path.basename(p) for p in subject_images]}")

    if mode in ("image", "both"):
        print(f"[shot {shot_id}] 文生图开始...")
        _generate_image(image_prompt, ref_path, subject_images)
        print(f"[shot {shot_id}] 文生图完成 -> {ref_path}")

    if mode in ("video", "both"):
        print(f"[shot {shot_id}] 图生视频开始...")
        _generate_video(ref_path, video_prompt, out_path)
        print(f"[shot {shot_id}] 图生视频完成 -> {out_path}")


if __name__ == "__main__":
    main()
