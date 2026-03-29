"""
文件名: synthesis.py
所属阶段: Stage 4 — Volcengine 视频生成
作用: 调用火山引擎 API，依次完成文生图（参考主图）与图生视频（复刻视频）。

方法/类列表:
    synthesis_node(state)                  — LangGraph 节点入口
    _generate_image(prompt, out_path)      — 调用文生图接口，保存 PNG
    _generate_video(image_path, prompt, out_path) — 调用图生视频接口，轮询并下载
    _poll_task(session, task_id, timeout)  — 轮询视频任务状态直至完成
    _build_headers()                       — 构建 Bearer 鉴权请求头

LangGraph 节点信息:
    节点函数: synthesis_node
    读取 State: shots[].image_prompt     — 静态首帧提示词
               shots[].video_prompt     — 动态运镜提示词
               shots[].frame_path       — 原视频首帧（用作图生视频的 first_frame）
               shots[].shot_id          — 分镜序号（用于输出文件命名）
               task_id                  — 用于输出目录
    写入 State: shots[].ref_image_path   — 参考主图路径
               shots[].output_video_path — 复刻视频路径
    上游节点: architect_node
    下游节点: END
"""

import base64
import json
import os
import time

import requests

from graph.state import AgentState, ShotData

# Volcengine 接入点（见方案文档第 9 节）
_DEFAULT_ENDPOINT = "https://ark.cn-beijing.volces.com/api/v3"
_DEFAULT_IMAGE_MODEL = "doubao-seedream-5.0-lite"
_DEFAULT_VIDEO_MODEL = "doubao-seedance-1-5-pro-251215"
_DEFAULT_IMAGE_SIZE = "2K"
_DEFAULT_VIDEO_RESOLUTION = "1080p"
_DEFAULT_VIDEO_DURATION = 5
_DEFAULT_TIMEOUT = 300  # 秒，含轮询总时长
_POLL_INTERVAL = 2  # 秒


def synthesis_node(state: AgentState) -> dict:
    """
    Stage 4 节点：逐分镜调用 Volcengine API 生成参考主图与复刻视频。

    流程：image_prompt → 文生图 → ref_image_path → 图生视频 → output_video_path

    读取 State:
        state["shots"]   — 含 image_prompt/video_prompt/frame_path/shot_id 的分镜列表
        state["task_id"] — 用于构建输出目录

    写入 State:
        shots[].ref_image_path    — Volcengine 生成的参考主图本地路径
        shots[].output_video_path — Volcengine 生成的复刻视频本地路径

    Args:
        state: LangGraph 共享状态。

    Returns:
        增量 State 字典：{"shots": List[ShotData]}（ref_image_path/output_video_path 已填充）

    Raises:
        RuntimeError: Volcengine API 返回错误或任务超时时抛出。
    """
    shots = state["shots"]
    task_id = state["task_id"]
    output_dir = os.path.join("output", task_id, "shots")
    os.makedirs(output_dir, exist_ok=True)

    updated_shots: list[ShotData] = []
    for shot in shots:
        shot_id = shot["shot_id"]

        # 文生图：image_prompt → 参考主图
        ref_image_path = os.path.join(output_dir, f"shot_{shot_id}_ref.png")
        _generate_image(shot["image_prompt"], ref_image_path)

        # 图生视频：参考主图 + video_prompt → 复刻视频
        output_video_path = os.path.join(output_dir, f"shot_{shot_id}_output.mp4")
        _generate_video(ref_image_path, shot["video_prompt"], output_video_path)

        updated_shot = dict(shot)
        updated_shot["ref_image_path"] = ref_image_path
        updated_shot["output_video_path"] = output_video_path
        updated_shots.append(updated_shot)

    return {"shots": updated_shots}


def _generate_image(prompt: str, out_path: str) -> None:
    """
    调用 Volcengine 文生图接口，将生成的图像保存至本地。

    API: POST {endpoint}/images/generations
    鉴权: Bearer token

    Args:
        prompt:   image_prompt 文本。
        out_path: 输出 PNG 文件路径。

    Raises:
        RuntimeError: API 返回非 2xx 状态码或响应缺少图像数据时抛出。
    """
    endpoint = os.getenv("VOLCENGINE_ENDPOINT", _DEFAULT_ENDPOINT).rstrip("/")
    model = os.getenv("VOLCENGINE_IMAGE_MODEL", _DEFAULT_IMAGE_MODEL)

    payload = {
        "model": model,
        "prompt": prompt,
        "size": _DEFAULT_IMAGE_SIZE,
        "response_format": "b64_json",
        "watermark": False,
    }

    response = requests.post(
        f"{endpoint}/images/generations",
        headers=_build_headers(),
        json=payload,
        timeout=60,
    )

    if not response.ok:
        raise RuntimeError(f"Volcengine 文生图失败 ({response.status_code}): {response.text}")

    data = response.json().get("data", [])
    if not data:
        raise RuntimeError("Volcengine 文生图返回空数据")

    b64 = data[0].get("b64_json") or ""
    if not b64:
        # 降级：尝试 url 字段
        url = data[0].get("url", "")
        if not url:
            raise RuntimeError("Volcengine 文生图响应缺少 b64_json 和 url 字段")
        img_bytes = requests.get(url, timeout=60).content
    else:
        img_bytes = base64.b64decode(b64)

    with open(out_path, "wb") as f:
        f.write(img_bytes)


def _generate_video(image_path: str, prompt: str, out_path: str) -> None:
    """
    调用 Volcengine 图生视频接口，轮询任务完成后下载视频文件。

    API:
        提交: POST {endpoint}/contents/generations/tasks
        轮询: GET  {endpoint}/contents/generations/tasks/{task_id}
    参考图角色: first_frame（使用生成的参考主图作为视频起始帧）

    Args:
        image_path: 参考主图本地路径（由 _generate_image 生成）。
        prompt:     video_prompt 文本。
        out_path:   输出 MP4 文件路径。

    Raises:
        RuntimeError: API 调用失败或任务超时/失败时抛出。
    """
    endpoint = os.getenv("VOLCENGINE_ENDPOINT", _DEFAULT_ENDPOINT).rstrip("/")
    model = os.getenv("VOLCENGINE_VIDEO_MODEL", _DEFAULT_VIDEO_MODEL)
    timeout = int(os.getenv("VOLCENGINE_TIMEOUT_SECONDS", str(_DEFAULT_TIMEOUT)))

    with open(image_path, "rb") as f:
        b64_image = base64.b64encode(f.read()).decode("utf-8")

    # 判断图片 MIME 类型
    ext = os.path.splitext(image_path)[1].lower()
    mime = "image/png" if ext == ".png" else "image/jpeg"

    payload = {
        "model": model,
        "task_type": "i2v",
        "content": [
            {"type": "text", "text": prompt},
            {
                "type": "image_url",
                "image_url": {"url": f"data:{mime};base64,{b64_image}"},
                "role": "first_frame",
            },
        ],
        "resolution": _DEFAULT_VIDEO_RESOLUTION,
        "duration": _DEFAULT_VIDEO_DURATION,
        "watermark": False,
        "return_last_frame": False,
    }

    response = requests.post(
        f"{endpoint}/contents/generations/tasks",
        headers=_build_headers(),
        json=payload,
        timeout=60,
    )

    if not response.ok:
        raise RuntimeError(f"Volcengine 视频任务提交失败 ({response.status_code}): {response.text}")

    task_id = response.json().get("id", "")
    if not task_id:
        raise RuntimeError("Volcengine 视频任务提交未返回 task id")

    video_url = _poll_task(endpoint, task_id, timeout)

    video_bytes = requests.get(video_url, timeout=120).content
    with open(out_path, "wb") as f:
        f.write(video_bytes)


def _poll_task(endpoint: str, task_id: str, timeout: int) -> str:
    """
    轮询 Volcengine 视频任务状态，直至 succeeded / failed / expired。

    Args:
        endpoint: Volcengine API 基址。
        task_id:  任务 ID。
        timeout:  总超时秒数。

    Returns:
        视频下载 URL。

    Raises:
        RuntimeError: 任务失败、过期或超时时抛出。
        TimeoutError: 超过 timeout 仍未完成时抛出。
    """
    deadline = time.time() + timeout
    while time.time() < deadline:
        time.sleep(_POLL_INTERVAL)
        resp = requests.get(
            f"{endpoint}/contents/generations/tasks/{task_id}",
            headers=_build_headers(),
            timeout=30,
        )
        if not resp.ok:
            raise RuntimeError(f"Volcengine 任务查询失败 ({resp.status_code}): {resp.text}")

        body = resp.json()
        status = body.get("status", "")

        if status == "succeeded":
            video_url = body.get("content", {}).get("video_url", "")
            if not video_url:
                raise RuntimeError("Volcengine 视频任务完成但未返回 video_url")
            return video_url

        if status in ("failed", "expired"):
            raise RuntimeError(f"Volcengine 视频任务 {task_id} 状态: {status}")

    raise TimeoutError(
        f"Volcengine 视频任务 {task_id} 在 {timeout}s 内未完成，请检查超时配置。"
    )


def _build_headers() -> dict:
    # 构建 Bearer 鉴权请求头，API Key 从环境变量读取
    api_key = os.getenv("VOLCENGINE_API_KEY", "").strip()
    if not api_key:
        raise RuntimeError("环境变量 VOLCENGINE_API_KEY 未设置")
    return {
        "Authorization": f"Bearer {api_key}",
        "Content-Type": "application/json",
    }
