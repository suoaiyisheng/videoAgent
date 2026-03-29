"""
文件名: splitter.py
所属阶段: Stage 1 — 分镜拆解
作用: 使用 PySceneDetect 检测镜头边界，通过 FFmpeg 提取首帧与导出片段。

方法/类列表:
    splitter_node(state)                    — LangGraph 节点入口
    _detect_scenes(video_path, threshold, min_len) — 调用 PySceneDetect 返回场景列表
    _extract_frame(video_path, sec, out_path)      — FFmpeg 提取单帧 JPG
    _extract_clip(video_path, start, duration, out_path) — FFmpeg 导出片段 MP4

LangGraph 节点信息:
    节点函数: splitter_node
    读取 State: video_path — 输入视频本地路径
    写入 State: shots — 含 shot_id/start_sec/end_sec/frame_path/clip_path 的分镜列表
                        frame_path → output/{task_id}/frames/
                        clip_path  → output/{task_id}/clips/
    上游节点: START
    下游节点: modeler_node
"""

import os
import subprocess
from datetime import datetime

from scenedetect import ContentDetector, detect

from graph.state import AgentState, ShotData

# 默认场景检测参数（见方案文档第 9.4 节）
DEFAULT_THRESHOLD = 27.0
DEFAULT_MIN_SCENE_LEN = 1.0  # 秒


def splitter_node(state: AgentState) -> dict:
    """
    Stage 1 节点：将输入视频按镜头边界切割，提取首帧与视频片段。

    读取 State:
        state["video_path"]  — 输入视频本地路径
        state["task_id"]     — 用于构建输出目录

    写入 State:
        shots — 每个元素包含 shot_id, start_sec, end_sec, frame_path, clip_path

    Args:
        state: LangGraph 共享状态。

    Returns:
        增量 State 字典：{"shots": List[ShotData]}

    Raises:
        FileNotFoundError: 输入视频文件不存在时抛出。
        RuntimeError: FFmpeg 调用失败时抛出。
    """
    video_path = state["video_path"]
    task_id = state["task_id"]

    if not os.path.exists(video_path):
        raise FileNotFoundError(f"输入视频不存在: {video_path}")

    frames_dir = os.path.join("output", task_id, "frames")
    clips_dir = os.path.join("output", task_id, "clips")
    os.makedirs(frames_dir, exist_ok=True)
    os.makedirs(clips_dir, exist_ok=True)

    # 磁盘缓存：若首帧文件已存在则跳过重新切割（根据已有帧文件重建 shots 列表）
    existing_frames = sorted(
        f for f in os.listdir(frames_dir) if f.endswith("_frame.jpg")
    )
    if existing_frames:
        print(f"[splitter] 从缓存加载 {len(existing_frames)} 个分镜帧（跳过重新切割）")
        shots: list[ShotData] = []
        for fname in existing_frames:
            shot_id = fname.replace("shot_", "").replace("_frame.jpg", "")
            frame_path = os.path.join(frames_dir, fname)
            clip_path = os.path.join(clips_dir, f"shot_{shot_id}_clip.mp4")
            shots.append(ShotData(
                shot_id=shot_id,
                start_sec=0.0,
                end_sec=0.0,
                frame_path=frame_path,
                clip_path=clip_path,
                image_prompt="",
                video_prompt="",
                ref_image_path="",
                output_video_path="",
            ))
        return {"shots": shots}

    scenes = _detect_scenes(video_path, DEFAULT_THRESHOLD, DEFAULT_MIN_SCENE_LEN)

    shots: list[ShotData] = []
    for i, (start_sec, end_sec) in enumerate(scenes):
        shot_id = f"{i + 1:02d}"
        frame_path = os.path.join(frames_dir, f"shot_{shot_id}_frame.jpg")
        clip_path = os.path.join(clips_dir, f"shot_{shot_id}_clip.mp4")

        _extract_frame(video_path, start_sec, frame_path)
        duration = max(0.05, end_sec - start_sec)
        _extract_clip(video_path, start_sec, duration, clip_path)

        shots.append(ShotData(
            shot_id=shot_id,
            start_sec=start_sec,
            end_sec=end_sec,
            frame_path=frame_path,
            clip_path=clip_path,
            image_prompt="",
            video_prompt="",
            ref_image_path="",
            output_video_path="",
        ))

    return {"shots": shots}


def _detect_scenes(
    video_path: str,
    threshold: float = DEFAULT_THRESHOLD,
    min_scene_len: float = DEFAULT_MIN_SCENE_LEN,
) -> list[tuple[float, float]]:
    """
    调用 PySceneDetect ContentDetector 检测镜头边界。

    降级策略：过滤后若无有效分镜，自动保留第一个检测结果确保流程不中断。

    Args:
        video_path:    视频文件路径。
        threshold:     切换灵敏度（默认 27.0，值越小越灵敏）。
        min_scene_len: 最短分镜时长（秒），过滤闪切噪声。

    Returns:
        (start_sec, end_sec) 元组列表，按时间升序排列。
    """
    raw_scenes = detect(video_path, ContentDetector(threshold=threshold))

    scenes = [
        (scene[0].get_seconds(), scene[1].get_seconds())
        for scene in raw_scenes
        if scene[1].get_seconds() - scene[0].get_seconds() >= min_scene_len
    ]

    if not scenes and raw_scenes:
        # 降级：保留第一个检测结果
        first = raw_scenes[0]
        scenes = [(first[0].get_seconds(), first[1].get_seconds())]

    return scenes


def _extract_frame(video_path: str, start_sec: float, out_path: str) -> None:
    """
    使用 FFmpeg 从视频中提取指定时间点的单帧 JPG。

    Args:
        video_path: 输入视频路径。
        start_sec:  目标时间点（秒，精度毫秒级）。
        out_path:   输出 JPG 文件路径。

    Raises:
        RuntimeError: FFmpeg 返回非零退出码时抛出。
    """
    cmd = [
        "ffmpeg", "-y",
        "-ss", f"{start_sec:.3f}",
        "-i", video_path,
        "-vframes", "1",
        "-q:v", "2",
        out_path,
    ]
    result = subprocess.run(cmd, capture_output=True, text=True)
    if result.returncode != 0:
        raise RuntimeError(f"FFmpeg 提取首帧失败: {result.stderr}")


def _extract_clip(
    video_path: str,
    start_sec: float,
    duration: float,
    out_path: str,
) -> None:
    """
    使用 FFmpeg 流复制导出视频片段，无重编码。

    Args:
        video_path: 输入视频路径。
        start_sec:  片段起始时间（秒）。
        duration:   片段时长（秒，最短 0.05s）。
        out_path:   输出 MP4 文件路径。

    Raises:
        RuntimeError: FFmpeg 返回非零退出码时抛出。
    """
    cmd = [
        "ffmpeg", "-y",
        "-ss", f"{start_sec:.3f}",
        "-i", video_path,
        "-t", f"{duration:.3f}",
        "-c", "copy",
        out_path,
    ]
    result = subprocess.run(cmd, capture_output=True, text=True)
    if result.returncode != 0:
        raise RuntimeError(f"FFmpeg 导出片段失败: {result.stderr}")
