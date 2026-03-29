"""
文件名: state.py
所属阶段: 公共模块
作用: 定义 LangGraph 共享状态结构 AgentState 与 ShotData。

方法/类列表:
    ShotData   — 单个分镜的全生命周期数据结构（Stage 1-4 依次填充）
    AgentState — 贯穿四个 Stage 的顶层状态
"""

from typing import TypedDict


class ShotData(TypedDict):
    shot_id: str             # 分镜编号，格式 "01"/"02"，由 Splitter 写入
    start_sec: float         # 分镜起始时间（秒），由 Splitter 写入
    end_sec: float           # 分镜结束时间（秒），由 Splitter 写入
    frame_path: str          # 首帧 JPG 本地路径，由 Splitter 写入
    clip_path: str           # 分镜片段 MP4 本地路径，由 Splitter 写入
    image_prompt: str        # 静态首帧提示词，由 Architect 写入
    video_prompt: str        # 动态运镜提示词，由 Architect 写入
    ref_image_path: str      # Volcengine 生成的参考主图路径，由 Synthesis 写入
    output_video_path: str   # Volcengine 生成的复刻视频路径，由 Synthesis 写入


class AgentState(TypedDict):
    task_id: str             # 全链路唯一追踪 ID，格式: vid_rec_YYYY_MM_DD_<hash>
    video_path: str          # 输入视频本地路径
    shots: list[ShotData]    # 分镜列表，贯穿全部 Stage
    identity_anchors: list   # 角色身份锚点表，由 Modeler 写入，Architect 只读
    error: str | None        # 节点异常信息，非空时触发错误路由至 END
