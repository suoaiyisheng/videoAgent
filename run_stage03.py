"""
临时验证脚本：从 Stage 2 输出直接跑 Stage 3（architect_node）。
用法：python run_stage03.py
"""
import json
import os
import sys

from dotenv import load_dotenv
load_dotenv()

TASK_ID = "vid_rec_2026_03_29_f21a7740"
BASE = os.path.join("output", TASK_ID)

# 加载 Stage 2 产出的 identity_anchors
with open(os.path.join(BASE, "identity_anchors.json"), encoding="utf-8") as f:
    identity_anchors = json.load(f)

# 从 frames/clips 文件名重建 shots 列表（start/end_sec 未知，填 0）
shots = []
frames_dir = os.path.join(BASE, "frames")
clips_dir = os.path.join(BASE, "clips")
for i in range(1, 25):
    shot_id = str(i).zfill(2)
    shots.append({
        "shot_id": shot_id,
        "start_sec": 0.0,
        "end_sec": 0.0,
        "frame_path": os.path.join(frames_dir, f"shot_{shot_id}_frame.jpg"),
        "clip_path": os.path.join(clips_dir, f"shot_{shot_id}_clip.mp4"),
        "image_prompt": "",
        "video_prompt": "",
        "ref_image_path": "",
        "output_video_path": "",
    })

state = {
    "task_id": TASK_ID,
    "video_path": "",
    "shots": shots,
    "identity_anchors": identity_anchors,
    "error": None,
}

print(f"[run_stage03] task_id: {TASK_ID}")
print(f"[run_stage03] 分镜数: {len(shots)}, 角色数: {len(identity_anchors)}")

from nodes.architect import architect_node
result = architect_node(state)

updated_shots = result["shots"]
print(f"\n[run_stage03] 完成，共 {len(updated_shots)} 个分镜：")
for s in updated_shots:
    print(f"  [{s['shot_id']}] image: {s['image_prompt'][:60]}...")
    print(f"        video: {s['video_prompt'][:60]}...")

print(f"\n输出已写入: {os.path.join(BASE, 'prompts.json')}")
