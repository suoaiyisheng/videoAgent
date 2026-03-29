"""
文件名: run_stage4.py
所属阶段: 公共模块
作用: 以磁盘缓存（prompts.json + identity_anchors.json + frames/）为输入，
      独立重跑 Stage 4（synthesis），不依赖 LangGraph checkpoint。

用法:
    python run_stage4.py [TASK_ID]
    python run_stage4.py  # 默认使用 vid_rec_2026_03_29_f21a7740
"""

import json
import os
import sys

from dotenv import load_dotenv

load_dotenv()

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

DEFAULT_TASK_ID = "vid_rec_2026_03_29_f21a7740"


def build_state(task_id: str) -> dict:
    task_dir = os.path.join("output", task_id)
    prompts_path = os.path.join(task_dir, "prompts.json")
    anchors_path = os.path.join(task_dir, "identity_anchors.json")

    if not os.path.exists(prompts_path):
        print(f"错误: {prompts_path} 不存在")
        sys.exit(1)
    if not os.path.exists(anchors_path):
        print(f"错误: {anchors_path} 不存在")
        sys.exit(1)

    with open(prompts_path, "r", encoding="utf-8") as f:
        prompts = json.load(f)
    with open(anchors_path, "r", encoding="utf-8") as f:
        identity_anchors = json.load(f)

    frames_dir = os.path.join(task_dir, "frames")
    clips_dir = os.path.join(task_dir, "clips")

    shots = []
    for p in prompts:
        sid = p["shot_id"]
        shots.append({
            "shot_id": sid,
            "start_sec": 0.0,
            "end_sec": 0.0,
            "frame_path": os.path.join(frames_dir, f"shot_{sid}_frame.jpg"),
            "clip_path": os.path.join(clips_dir, f"shot_{sid}_clip.mp4"),
            "image_prompt": p["image_prompt"],
            "video_prompt": p["video_prompt"],
            "ref_image_path": "",
            "output_video_path": "",
        })

    missing = [s["shot_id"] for s in shots if not os.path.exists(s["frame_path"])]
    if missing:
        print(f"警告: 以下分镜首帧缺失，将跳过参考图注入: {missing}")

    return {
        "task_id": task_id,
        "video_path": "",
        "shots": shots,
        "identity_anchors": identity_anchors,
        "error": None,
    }


def main():
    task_id = sys.argv[1] if len(sys.argv) > 1 else DEFAULT_TASK_ID
    print(f"[Stage 4] task_id: {task_id}")

    state = build_state(task_id)
    print(f"[Stage 4] 加载完成: {len(state['shots'])} 个分镜，{len(state['identity_anchors'])} 个角色锚点")

    from nodes.synthesis import synthesis_node
    result = synthesis_node(state)

    shots_out = result["shots"]
    print(f"\n[Stage 4] 完成，共生成 {len(shots_out)} 个分镜输出:")
    for s in shots_out:
        ref = s.get("ref_image_path", "")
        vid = s.get("output_video_path", "")
        ref_ok = "✓" if os.path.exists(ref) else "✗"
        vid_ok = "✓" if os.path.exists(vid) else "✗"
        print(f"  分镜 {s['shot_id']}: ref_image {ref_ok}  output_video {vid_ok}")


if __name__ == "__main__":
    main()
