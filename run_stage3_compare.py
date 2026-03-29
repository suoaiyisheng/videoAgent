"""
文件名: run_stage3_compare.py
所属阶段: 公共模块
作用: 以 vid_rec_2026_03_29_f21a7740 为 baseline，重跑 Stage 3（architect），
      对比修改前后的 prompts.json 差异。

用法:
    python run_stage3_compare.py
"""

import json
import os
import shutil
import sys

from dotenv import load_dotenv

load_dotenv()

TASK_ID = "vid_rec_2026_03_29_f21a7740"
TASK_DIR = os.path.join("output", TASK_ID)
PROMPTS_PATH = os.path.join(TASK_DIR, "prompts.json")
BASELINE_PATH = os.path.join(TASK_DIR, "prompts_baseline.json")
NEW_PROMPTS_PATH = os.path.join(TASK_DIR, "prompts_v2.json")

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from langgraph.checkpoint.sqlite import SqliteSaver
from nodes.architect import architect_node
from graph.state import AgentState


def load_state_from_checkpoint() -> AgentState:
    config = {"configurable": {"thread_id": TASK_ID}}
    with SqliteSaver.from_conn_string(os.path.join("output", "checkpoints.db")) as cp:
        state = cp.get(config)
    return state["channel_values"]


def diff_prompts(baseline: list, new: list) -> None:
    baseline_map = {item["shot_id"]: item for item in baseline}
    new_map = {item["shot_id"]: item for item in new}

    changes = []
    for sid in sorted(new_map.keys()):
        old = baseline_map.get(sid, {})
        nw = new_map[sid]
        img_changed = old.get("image_prompt", "") != nw.get("image_prompt", "")
        vid_changed = old.get("video_prompt", "") != nw.get("video_prompt", "")
        if img_changed or vid_changed:
            changes.append(sid)
            print(f"\n{'='*60}")
            print(f"分镜 {sid}")
            if img_changed:
                print(f"\n  [image_prompt] 修改前:")
                print(f"    {old.get('image_prompt','(空)')}")
                print(f"  [image_prompt] 修改后:")
                print(f"    {nw['image_prompt']}")
            if vid_changed:
                print(f"\n  [video_prompt] 修改前:")
                print(f"    {old.get('video_prompt','(空)')}")
                print(f"  [video_prompt] 修改后:")
                print(f"    {nw['video_prompt']}")

    print(f"\n{'='*60}")
    print(f"共 {len(new)} 个分镜，发生变化：{len(changes)} 个（{', '.join(changes) if changes else '无'}）")


def main():
    # 1. 加载 baseline
    if not os.path.exists(PROMPTS_PATH):
        print(f"错误: {PROMPTS_PATH} 不存在，无法对比。")
        sys.exit(1)

    with open(PROMPTS_PATH, "r", encoding="utf-8") as f:
        baseline_prompts = json.load(f)

    # 2. 备份 baseline
    shutil.copy2(PROMPTS_PATH, BASELINE_PATH)
    print(f"✓ baseline 已备份至: {BASELINE_PATH}")

    # 3. 删除缓存，强制重跑
    os.remove(PROMPTS_PATH)
    print(f"✓ 已删除缓存: {PROMPTS_PATH}")

    # 4. 从 checkpoint 加载 state，再用磁盘 identity_anchors.json 修正锚点
    print(f"✓ 从 checkpoint 加载 State...")
    state = load_state_from_checkpoint()

    anchors_json_path = os.path.join(TASK_DIR, "identity_anchors.json")
    if os.path.exists(anchors_json_path):
        with open(anchors_json_path, "r", encoding="utf-8") as f:
            disk_anchors = json.load(f)
        if disk_anchors != state.get("identity_anchors"):
            print(f"⚠ checkpoint 锚点与磁盘不一致，以 {anchors_json_path} 为准（{len(disk_anchors)} 个角色）")
            state = dict(state)
            state["identity_anchors"] = disk_anchors

    # 5. 重跑 architect_node（使用更新后的 prompt）
    print(f"✓ 开始重跑 Stage 3（architect）...")
    result = architect_node(state)

    # 6. 保存新结果到 prompts_v2.json
    new_prompts = [
        {"shot_id": s["shot_id"], "image_prompt": s["image_prompt"], "video_prompt": s["video_prompt"]}
        for s in result["shots"]
    ]
    with open(NEW_PROMPTS_PATH, "w", encoding="utf-8") as f:
        json.dump(new_prompts, f, ensure_ascii=False, indent=2)
    print(f"✓ 新结果已保存至: {NEW_PROMPTS_PATH}")

    # 7. 将新 prompts.json 替换为新版本（方便后续流程）
    shutil.copy2(NEW_PROMPTS_PATH, PROMPTS_PATH)
    print(f"✓ prompts.json 已更新为新版本")

    # 8. Diff 对比
    print(f"\n{'='*60}")
    print("DIFF: baseline vs V2（仅显示有变化的分镜）")
    print(f"{'='*60}")
    diff_prompts(baseline_prompts, new_prompts)


if __name__ == "__main__":
    main()
