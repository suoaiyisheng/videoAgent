"""
文件名: synthesis.py
所属阶段: Stage 4 — Volcengine 视频生成
作用: 调用火山引擎 API，依次完成文生图（参考主图）与图生视频（复刻视频）。
      文生图后端可通过 IMAGE_BACKEND 环境变量切换（volcengine / openrouter）。

方法/类列表:
    synthesis_node(state)                               — LangGraph 节点入口
    _extract_subject_images(prompt, ref_map)            — 从 prompt 解析参考图N并返回路径列表
    _generate_image(prompt, out_path, subject_images)   — 调用文生图接口（按 IMAGE_BACKEND 分发），保存 PNG
    _generate_image_volcengine(prompt, out_path, subject_images) — Volcengine 文生图实现
    _generate_image_openrouter(prompt, out_path)        — OpenRouter gemini-2.5-flash-image 文生图实现
    _generate_video(image_path, prompt, out_path)       — 调用图生视频接口，轮询并下载
    _poll_task(session, task_id, timeout)               — 轮询视频任务状态直至完成
    _build_headers()                                    — 构建 Volcengine Bearer 鉴权请求头

LangGraph 节点信息:
    节点函数: synthesis_node
    读取 State: shots[].image_prompt     — 静态首帧提示词
               shots[].video_prompt     — 动态运镜提示词
               shots[].frame_path       — 原视频首帧（用作图生视频的 first_frame）
               shots[].shot_id          — 分镜序号（用于输出文件命名）
               identity_anchors         — 角色身份锚点表（含 ref_image_path）
               task_id                  — 用于输出目录
    写入 State: shots[].ref_image_path   — 参考主图路径
               shots[].output_video_path — 复刻视频路径
    上游节点: architect_node
    下游节点: END
"""

import base64
import json
import os
import re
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

# OpenRouter 文生图
_OPENROUTER_ENDPOINT = "https://openrouter.ai/api/v1"
_DEFAULT_OPENROUTER_IMAGE_MODEL = "google/gemini-2.5-flash-image"


def synthesis_node(state: AgentState) -> dict:
    """
    Stage 4 节点：逐分镜调用 Volcengine API 生成参考主图与复刻视频。

    流程：image_prompt + identity_anchors → 文生图（含 subject_reference）→ ref_image_path
          → 图生视频 → output_video_path

    读取 State:
        state["shots"]            — 含 image_prompt/video_prompt/frame_path/shot_id 的分镜列表
        state["identity_anchors"] — 角色身份锚点表（含 ref_image_path，用于 subject_reference）
        state["task_id"]          — 用于构建输出目录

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
    identity_anchors = state.get("identity_anchors", [])
    output_dir = os.path.join("output", task_id, "shots")
    os.makedirs(output_dir, exist_ok=True)

    # 构建 参考图N → ref_image_path 映射
    ref_map: dict[str, str] = {
        anchor["id"]: anchor.get("ref_image_path", "")
        for anchor in identity_anchors
        if anchor.get("id") and anchor.get("ref_image_path")
    }
    print(f"[synthesis] 身份锚点参考图映射: { {k: v for k, v in ref_map.items()} }")

    updated_shots: list[ShotData] = []
    for shot in shots:
        shot_id = shot["shot_id"]
        image_prompt = shot["image_prompt"]

        subject_images = _extract_subject_images(image_prompt, ref_map)
        print(f"[synthesis] 分镜 {shot_id} 参考图注入: {[os.path.basename(p) for p in subject_images]}")

        ref_image_path = os.path.join(output_dir, f"shot_{shot_id}_ref.png")
        if os.path.exists(ref_image_path):
            print(f"[synthesis] 分镜 {shot_id} ref_image 已存在，跳过文生图")
        else:
            try:
                _generate_image(image_prompt, ref_image_path, subject_images)
            except RuntimeError as e:
                if "SensitiveContent" in str(e):
                    print(f"[synthesis][SKIP] 分镜 {shot_id} 文生图被内容审核拦截，跳过: {e}")
                else:
                    raise

        updated_shot = dict(shot)
        updated_shot["ref_image_path"] = ref_image_path
        updated_shot["output_video_path"] = os.path.join(output_dir, f"shot_{shot_id}_output.mp4")
        updated_shots.append(updated_shot)

    print(f"[synthesis] 所有分镜文生图完成，开始图生视频...")

    for shot in updated_shots:
        shot_id = shot["shot_id"]
        output_video_path = shot["output_video_path"]
        if os.path.exists(output_video_path):
            print(f"[synthesis] 分镜 {shot_id} output_video 已存在，跳过图生视频")
        elif not os.path.exists(shot["ref_image_path"]):
            print(f"[synthesis][SKIP] 分镜 {shot_id} 无 ref_image（文生图被跳过），跳过图生视频")
        else:
            try:
                _generate_video(shot["ref_image_path"], shot["video_prompt"], output_video_path)
            except RuntimeError as e:
                if "SensitiveContent" in str(e):
                    print(f"[synthesis][SKIP] 分镜 {shot_id} 图生视频被内容审核拦截，跳过: {e}")
                else:
                    raise

    return {"shots": updated_shots}


def _extract_subject_images(prompt: str, ref_map: dict[str, str]) -> list[str]:
    """
    从 prompt 文本中按出现顺序提取所有"参考图N"引用，去重并返回对应的本地图片路径列表。
    路径不存在或未在 ref_map 中的引用会被跳过并打印警告。

    Args:
        prompt:  image_prompt 文本，可能包含"参考图1"、"参考图2"等引用。
        ref_map: {"参考图1": "/path/to/img.jpg", ...} 映射。

    Returns:
        已去重、按首次出现顺序排列的图片本地路径列表。
    """
    seen: set[str] = set()
    result: list[str] = []
    for ref_id in re.findall(r'参考图\d+', prompt):
        if ref_id in seen:
            continue
        seen.add(ref_id)
        path = ref_map.get(ref_id, "")
        if not path:
            print(f"[synthesis][WARN] {ref_id} 未在 identity_anchors 中找到，跳过")
            continue
        if not os.path.exists(path):
            print(f"[synthesis][WARN] {ref_id} 对应文件不存在: {path}，跳过")
            continue
        result.append(path)
    return result


def _generate_image(prompt: str, out_path: str, subject_images: list[str] | None = None) -> None:
    """
    文生图入口，根据 IMAGE_BACKEND 环境变量分发至对应后端。

    IMAGE_BACKEND=volcengine（默认）→ _generate_image_volcengine()
    IMAGE_BACKEND=openrouter         → _generate_image_openrouter()

    Args:
        prompt:         image_prompt 文本。
        out_path:       输出 PNG 文件路径。
        subject_images: 角色参考图本地路径列表（openrouter 后端暂不支持，会打印警告）。
    """
    backend = os.getenv("IMAGE_BACKEND", "volcengine").strip().lower()
    if backend == "openrouter":
        if subject_images:
            print(f"[synthesis][WARN] IMAGE_BACKEND=openrouter 暂不支持 subject_reference，参考图注入将被忽略")
        _generate_image_openrouter(prompt, out_path)
    else:
        _generate_image_volcengine(prompt, out_path, subject_images)


def _generate_image_volcengine(prompt: str, out_path: str, subject_images: list[str] | None = None) -> None:
    """
    调用 Volcengine 文生图接口，将生成的图像保存至本地。
    若提供 subject_images，将以 subject_reference 参数注入角色参考图锁定外貌。

    API: POST {endpoint}/images/generations
    鉴权: Bearer token

    Args:
        prompt:         image_prompt 文本。
        out_path:       输出 PNG 文件路径。
        subject_images: 角色参考图本地路径列表，按 prompt 中参考图N 出现顺序排列。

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

    if subject_images:
        ref_image_list = []
        for img_path in subject_images:
            with open(img_path, "rb") as f:
                b64 = base64.b64encode(f.read()).decode("utf-8")
            ext = os.path.splitext(img_path)[1].lower()
            mime = "image/png" if ext == ".png" else "image/jpeg"
            ref_image_list.append(f"data:{mime};base64,{b64}")
        payload["image"] = ref_image_list if len(ref_image_list) > 1 else ref_image_list[0]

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
        raise RuntimeError("Volcengine 文生图��回空数据")

    b64 = data[0].get("b64_json") or ""
    if not b64:
        url = data[0].get("url", "")
        if not url:
            raise RuntimeError("Volcengine 文生图响应缺少 b64_json 和 url 字段")
        img_bytes = requests.get(url, timeout=60).content
    else:
        img_bytes = base64.b64decode(b64)

    with open(out_path, "wb") as f:
        f.write(img_bytes)


def _generate_image_openrouter(prompt: str, out_path: str) -> None:
    """
    调用 OpenRouter google/gemini-2.5-flash-image 文生图接口，将生成图像保存至本地。

    API: POST https://openrouter.ai/api/v1/images/generations
    鉴权: Bearer OPENROUTER_API_KEY

    Args:
        prompt:   image_prompt 文本。
        out_path: 输出 PNG 文件路径。

    Raises:
        RuntimeError: API 返回非 2xx 或响应缺少图像数据时抛出。
    """
    api_key = os.getenv("OPENROUTER_API_KEY", "").strip()
    if not api_key:
        raise RuntimeError("环境变量 OPENROUTER_API_KEY 未设置")

    model = os.getenv("OPENROUTER_IMAGE_MODEL", _DEFAULT_OPENROUTER_IMAGE_MODEL)

    response = requests.post(
        f"{_OPENROUTER_ENDPOINT}/images/generations",
        headers={
            "Authorization": f"Bearer {api_key}",
            "Content-Type": "application/json",
        },
        json={
            "model": model,
            "prompt": prompt,
            "n": 1,
            "response_format": "b64_json",
        },
        timeout=120,
    )

    if not response.ok:
        raise RuntimeError(f"OpenRouter 文生图失败 ({response.status_code}): {response.text}")

    data = response.json().get("data", [])
    if not data:
        raise RuntimeError("OpenRouter 文生图返回空数据")

    b64 = data[0].get("b64_json") or ""
    if not b64:
        url = data[0].get("url", "")
        if not url:
            raise RuntimeError("OpenRouter 文生图响应缺少 b64_json 和 url 字段")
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
