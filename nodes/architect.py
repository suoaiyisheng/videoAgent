"""
文件名: architect.py
所属阶段: Stage 3 — 分镜描述架构师
作用: 批量调用 qwen3-vl（OpenRouter），一次请求传入全部分镜首帧图片 + 身份锚点，
      生成符合 Volcengine 要求的 image_prompt 与 video_prompt。

方法/类列表:
    architect_node(state)              — LangGraph 节点入口，将分镜分批并行处理
    _invoke_chunk(chunk, ...)          — 单个 batch 的 LLM 调用，返回 shot_id 映射
    _build_multimodal_content(shots, anchors_text) — 构造含图片的多模态消息内容
    _parse_batch_result(raw, shots)    — 解析 LLM JSON 数组输出，补全缺失分镜

LangGraph 节点信息:
    节点函数: architect_node
    读取 State: shots[].shot_id       — 分镜序号
               shots[].frame_path    — 分镜首帧图片路径
               shots[].start_sec     — 分镜起始时间
               shots[].end_sec       — 分镜结束时间
               identity_anchors      — Stage 2 输出的角色身份锚点表
    写入 State: shots[].image_prompt  — 静态首帧描述
               shots[].video_prompt  — 动态运镜描述
    上游节点: modeler_node
    下游节点: synthesis_node
"""

import base64
import json
import os
from concurrent.futures import ThreadPoolExecutor, as_completed

from langchain_openai import ChatOpenAI
from tenacity import retry, stop_after_attempt, wait_exponential, retry_if_exception_type

from graph.state import AgentState, ShotData
from prompts.architect_prompt import ARCHITECT_SYSTEM_PROMPT
from utils.trace import build_config

BATCH_SIZE = 6


class ArchitectError(Exception):
    """LLM 返回内容无法解析为合法 JSON 时抛出。"""


def architect_node(state: AgentState) -> dict:
    """
    Stage 3 节点：批量为所有分镜生成双提示词（Image Prompt + Video Prompt）。

    将全部分镜首帧图片 + 身份锚点打包进单次多模态请求，返回 JSON 数组后解析。
    qwen3-vl-235b context 262k tokens，足以容纳 24 张压缩帧图片与文字描述。

    读取 State:
        state["shots"]            — 含 shot_id/frame_path/start_sec/end_sec 的分镜列表
        state["identity_anchors"] — Stage 2 输出的角色身份锚点表

    写入 State（追加到各 ShotData）:
        shot["image_prompt"] — 静态首帧描述，供 Volcengine 文生图使用
        shot["video_prompt"] — 动态运镜描述，供 Volcengine 图生视频使用

    Returns:
        增量 State 字典：{"shots": List[ShotData]}（image_prompt/video_prompt 已填充）

    Raises:
        ArchitectError: LLM 返回内容无法解析时抛出。
    """
    shots = state["shots"]
    task_id = state["task_id"]
    identity_anchors = state.get("identity_anchors", [])

    # 磁盘缓存：若 prompts.json 已存在则跳过 LLM 调用
    cache_path = os.path.join("output", task_id, "prompts.json")
    if os.path.exists(cache_path):
        print(f"[architect] 从缓存加载 prompts: {cache_path}")
        with open(cache_path, "r", encoding="utf-8") as f:
            cached = {item["shot_id"]: item for item in json.load(f)}
        updated_shots: list[ShotData] = []
        for shot in shots:
            updated_shot = dict(shot)
            entry = cached.get(shot["shot_id"], {})
            updated_shot["image_prompt"] = entry.get("image_prompt", "")
            updated_shot["video_prompt"] = entry.get("video_prompt", "")
            updated_shots.append(updated_shot)
        return {"shots": updated_shots}

    anchors_text = json.dumps(identity_anchors, ensure_ascii=False, indent=2)

    llm = ChatOpenAI(
        model="qwen/qwen3-vl-235b-a22b-instruct",
        base_url="https://openrouter.ai/api/v1",
        api_key=os.environ.get("OPENROUTER_API_KEY"),
    )
    config = build_config(state, "architect")

    chunks = [shots[i:i + BATCH_SIZE] for i in range(0, len(shots), BATCH_SIZE)]
    print(f"[architect] 共 {len(shots)} 个分镜，分 {len(chunks)} 个 batch 并行处理（每批最多 {BATCH_SIZE} 张）")

    result_map: dict[str, tuple[str, str]] = {}
    with ThreadPoolExecutor(max_workers=len(chunks)) as executor:
        futures = {
            executor.submit(_invoke_chunk, chunk, anchors_text, llm, config, idx, len(chunks)): idx
            for idx, chunk in enumerate(chunks)
        }
        for future in as_completed(futures):
            result_map.update(future.result())

    updated_shots: list[ShotData] = []
    for shot in shots:
        updated_shot = dict(shot)
        sid = shot["shot_id"]
        if sid in result_map:
            updated_shot["image_prompt"], updated_shot["video_prompt"] = result_map[sid]
        else:
            print(f"[WARN] 分镜 {sid} 在所有 batch 响应中缺失，使用占位提示词。")
            updated_shot["image_prompt"] = f"[分镜{sid} image_prompt 缺失，请手动填写]"
            updated_shot["video_prompt"] = f"[分镜{sid} video_prompt 缺失，请手动填写]"
        updated_shots.append(updated_shot)

    # 写入磁盘缓存
    os.makedirs(os.path.dirname(cache_path), exist_ok=True)
    prompts_data = [
        {"shot_id": s["shot_id"], "image_prompt": s["image_prompt"], "video_prompt": s["video_prompt"]}
        for s in updated_shots
    ]
    with open(cache_path, "w", encoding="utf-8") as f:
        json.dump(prompts_data, f, ensure_ascii=False, indent=2)

    return {"shots": updated_shots}


def _invoke_chunk(
    chunk: list[ShotData],
    anchors_text: str,
    llm: ChatOpenAI,
    config: dict,
    batch_idx: int,
    total: int,
) -> dict[str, tuple[str, str]]:
    """单个 batch 的 LLM 调用，返回 shot_id -> (image_prompt, video_prompt) 映射。"""
    human_content = _build_multimodal_content(chunk, anchors_text)
    messages = [
        {"role": "system", "content": ARCHITECT_SYSTEM_PROMPT},
        {"role": "user", "content": human_content},
    ]

    @retry(
        retry=retry_if_exception_type(Exception),
        stop=stop_after_attempt(3),
        wait=wait_exponential(multiplier=2, min=4, max=30),
        reraise=True,
    )
    def _call():
        return llm.invoke(messages, config=config)

    shot_ids = [s["shot_id"] for s in chunk]
    print(f"[architect] batch {batch_idx + 1}/{total} 开始，分镜: {shot_ids}")
    response = _call()
    results = _parse_batch_result(response.content, chunk)
    print(f"[architect] batch {batch_idx + 1}/{total} 完成")
    return {shot["shot_id"]: prompts for shot, prompts in zip(chunk, results)}


def _build_multimodal_content(shots: list[ShotData], anchors_text: str) -> list[dict]:
    """
    构造多模态消息内容：身份锚点 + 每个分镜的（文字标签 + 首帧图片）交替排列。
    LLM 可将每张图片与对应分镜序号直接关联，生成准确的画面描述。
    """
    content = [
        {
            "type": "text",
            "text": (
                f"身份锚点表：\n{anchors_text}\n\n"
                "以下是本次视频的全部分镜首帧图片，请一次性为所有分镜生成双提示词：\n"
            ),
        }
    ]

    for shot in shots:
        start = shot.get("start_sec", 0)
        end = shot.get("end_sec", 0)
        content.append({
            "type": "text",
            "text": f"\n分镜 {shot['shot_id']}（{start:.2f}s — {end:.2f}s，时长 {end - start:.2f}s）：",
        })

        frame_path = shot.get("frame_path", "")
        if frame_path and os.path.exists(frame_path):
            with open(frame_path, "rb") as f:
                b64 = base64.b64encode(f.read()).decode("utf-8")
            content.append({
                "type": "image_url",
                "image_url": {"url": f"data:image/jpeg;base64,{b64}"},
            })
        else:
            print(f"[architect] 警告：分镜 {shot.get('shot_id')} 首帧不存在: {frame_path}")

    return content


def _parse_batch_result(raw, shots: list[ShotData]) -> list[tuple[str, str]]:
    """
    解析 LLM 返回的 JSON 数组，按 shot_id 对齐，缺失分镜用占位符补全。

    Returns:
        与 shots 顺序一致的 (image_prompt, video_prompt) 元组列表。
    """
    if isinstance(raw, list):
        raw = "".join(
            part.get("text", "") if isinstance(part, dict) else str(part)
            for part in raw
        )
    text = raw.strip()
    if text.startswith("```"):
        lines = text.splitlines()
        text = "\n".join(line for line in lines if not line.startswith("```")).strip()

    try:
        data = json.loads(text)
    except json.JSONDecodeError as e:
        raise ArchitectError(
            f"Architect LLM 返回内容无法解析为 JSON。原文：{raw[:300]}"
        ) from e

    if not isinstance(data, list):
        raise ArchitectError(
            f"Architect LLM 返回格式错误，期望 JSON 数组。原文：{raw[:300]}"
        )

    # 以 shot_id 为 key 建立映射，防止 LLM 返回顺序错乱
    # state_check 字段（V4.4 CoT 推理）仅用于调试，不存入 ShotData
    result_map: dict[str, tuple[str, str]] = {}
    for item in data:
        sid = str(item.get("shot_id", "")).zfill(2)
        image_prompt = item.get("image_prompt", "")
        video_prompt = item.get("video_prompt", "")
        if item.get("state_check"):
            print(f"[architect][state_check] 分镜 {sid}: {item['state_check']}")
        if image_prompt and video_prompt:
            result_map[sid] = (image_prompt, video_prompt)

    results = []
    for shot in shots:
        sid = shot["shot_id"]
        if sid in result_map:
            results.append(result_map[sid])
        else:
            print(f"[WARN] 分镜 {sid} 在 LLM 响应中缺失，使用占位提示词。")
            results.append((
                f"[分镜{sid} image_prompt 缺失，请手动填写]",
                f"[分镜{sid} video_prompt 缺失，请手动填写]",
            ))

    return results
