"""
文件名: server.py
所属阶段: 公共模块
作用: 提供 REST API 入口，支持创建视频复刻任务与查询任务状态。

方法/类列表:
    create_task(request)      — POST /tasks，同步执行 Pipeline，返回 task_id
    get_task(task_id)         — GET /tasks/{task_id}，查询任务状态与输出目录
"""

import os
import threading
from typing import Optional

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel

from graph.graph import make_task_id, build_workflow
from graph.state import AgentState

app = FastAPI(title="VideoAgent API", version="1.0.0")

# 内存任务状态表（key: task_id）
_tasks: dict[str, dict] = {}
_tasks_lock = threading.Lock()


class CreateTaskRequest(BaseModel):
    video_path: str
    scene_threshold: float = 27.0
    min_scene_len: float = 1.0


class CreateTaskResponse(BaseModel):
    task_id: str
    status: str


class TaskStatusResponse(BaseModel):
    task_id: str
    status: str
    shots_count: Optional[int] = None
    output_dir: Optional[str] = None
    error: Optional[str] = None


@app.post("/tasks", response_model=CreateTaskResponse)
def create_task(request: CreateTaskRequest) -> CreateTaskResponse:
    """
    创建视频复刻任务，同步执行完整 Pipeline。

    请求体:
        video_path:      输入视频本地路径
        scene_threshold: 场景检测灵敏度（默认 27.0）
        min_scene_len:   最短分镜时长秒数（默认 1.0）

    Returns:
        task_id 与初始状态 "running"（同步完成后为 "completed" 或 "failed"）。

    Raises:
        HTTPException 400: 视频文件不存在时。
    """
    if not os.path.exists(request.video_path):
        raise HTTPException(status_code=400, detail=f"视频文件不存在: {request.video_path}")

    task_id = make_task_id()

    with _tasks_lock:
        _tasks[task_id] = {"status": "running", "shots_count": None, "error": None}

    initial_state: AgentState = {
        "task_id": task_id,
        "video_path": request.video_path,
        "shots": [],
        "identity_anchors": [],
        "error": None,
    }

    config = {
        "configurable": {"thread_id": task_id},
        "metadata": {"task_id": task_id, "pipeline_version": "V4.3"},
        "tags": ["videoagent"],
    }

    try:
        workflow = build_workflow()
        final_state = workflow.invoke(initial_state, config=config)

        with _tasks_lock:
            if final_state.get("error"):
                _tasks[task_id]["status"] = "failed"
                _tasks[task_id]["error"] = final_state["error"]
            else:
                _tasks[task_id]["status"] = "completed"
                _tasks[task_id]["shots_count"] = len(final_state.get("shots", []))
                _tasks[task_id]["output_dir"] = os.path.join("output", task_id)

    except Exception as exc:
        with _tasks_lock:
            _tasks[task_id]["status"] = "failed"
            _tasks[task_id]["error"] = str(exc)

    with _tasks_lock:
        status = _tasks[task_id]["status"]

    return CreateTaskResponse(task_id=task_id, status=status)


@app.get("/tasks/{task_id}", response_model=TaskStatusResponse)
def get_task(task_id: str) -> TaskStatusResponse:
    """
    查询任务状态与输出目录。

    Args:
        task_id: 由 POST /tasks 返回的任务 ID。

    Returns:
        任务状态、分镜数量、输出目录路径。

    Raises:
        HTTPException 404: task_id 不存在时。
    """
    with _tasks_lock:
        task = _tasks.get(task_id)

    if task is None:
        raise HTTPException(status_code=404, detail=f"任务不存在: {task_id}")

    return TaskStatusResponse(
        task_id=task_id,
        status=task["status"],
        shots_count=task.get("shots_count"),
        output_dir=task.get("output_dir"),
        error=task.get("error"),
    )
