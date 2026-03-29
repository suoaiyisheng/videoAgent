"""
文件名: modeler.py
所属阶段: Stage 2 — 全局角色建模
作用: 对所有分镜首帧一次性批量建模，提取跨状态演变的角色生物特征锚点表。

方法/类列表:
    modeler_node(state)        — LangGraph 节点入口，调用 GPT-5（OpenRouter）完成角色建模
    _build_image_inputs(shots) — 将首帧路径转换为 OpenAI 多模态消息格式
    _parse_anchors(raw)        — 解析 LLM JSON 输出，返回 identity_anchors 列表

LangGraph 节点信息:
    节点函数: modeler_node
    读取 State: shots[].frame_path — 各分镜首帧本地路径
    写入 State: identity_anchors   — 角色生物特征锚点表 (List[dict])
    上游节点: splitter_node
    下游节点: architect_node
"""

import base64
import json
import os

from langchain_openai import ChatOpenAI
from tenacity import retry, stop_after_attempt, wait_exponential, retry_if_exception_type

from graph.state import AgentState, ShotData
from prompts.modeler_prompt import MODELER_SYSTEM_PROMPT
from utils.trace import build_config


class ModelingError(Exception):
    """LLM 返回内容无法解析为合法 JSON 时抛出。"""


def modeler_node(state: AgentState) -> dict:
    """
    Stage 2 节点：对全部分镜首帧进行一次性批量角色建模。

    将所有 ShotData.frame_path 对应的首帧图片拼装为多模态输入，
    调用 Gemini 1.5 Pro 提取跨状态的角色生物特征，忽略服装/发型/体型变化，
    聚焦于瞳色、鼻型、疤痕、面部比例等不变特征。

    读取 State:
        state["shots"]   — 含 frame_path 的分镜列表
        state["task_id"] — 用于 LangSmith trace 关联

    写入 State:
        identity_anchors — 角色生物特征锚点表

    Args:
        state: LangGraph 共享状态，必须包含已填充 frame_path 的 shots 列表。

    Returns:
        增量 State 字典：{"identity_anchors": List[dict]}
        每个 dict 格式：{"id": "参考图N", "bio_features": "...", "initial_state": "..."}

    Raises:
        ModelingError: LLM 返回内容无法解析为合法 JSON 时抛出。
    """
    shots = state["shots"]
    task_id = state["task_id"]

    # 磁盘缓存：若 identity_anchors.json 已存在则跳过 LLM 调用
    cache_path = os.path.join("output", task_id, "identity_anchors.json")
    if os.path.exists(cache_path):
        print(f"[modeler] 从缓存加载 identity_anchors: {cache_path}")
        with open(cache_path, "r", encoding="utf-8") as f:
            return {"identity_anchors": json.load(f)}

    llm = ChatOpenAI(
        model="qwen/qwen3-vl-235b-a22b-instruct",
        base_url="https://openrouter.ai/api/v1",
        api_key=os.environ.get("OPENROUTER_API_KEY"),
    )
    config = build_config(state, "modeler")

    # 构造多模态消息：system + human（每张图片前加分镜标签）
    image_content = _build_image_inputs(shots)
    print(f"[modeler] 实际传入图片数: {len(image_content)} / {len(shots)}")

    human_content = [
        {"type": "text", "text": "以下是本次视频的所有分镜首帧，请提取角色生物特征表：\n"}
    ]
    human_content.extend(image_content)

    messages = [
        {"role": "system", "content": MODELER_SYSTEM_PROMPT},
        {"role": "user", "content": human_content},
    ]

    @retry(
        retry=retry_if_exception_type(Exception),
        stop=stop_after_attempt(3),
        wait=wait_exponential(multiplier=2, min=4, max=30),
        reraise=True,
    )
    def _invoke():
        return llm.invoke(messages, config=config)

    response = _invoke()
    identity_anchors = _parse_anchors(response.content)

    # 顺序重新编号（参考图1、参考图2…），优先用 best_solo_shot_id 回查 ref_image_path
    shot_frame_map = {s["shot_id"]: s.get("frame_path", "") for s in shots}
    for i, anchor in enumerate(identity_anchors, start=1):
        anchor["id"] = f"参考图{i}"
        solo_shot_id = str(anchor.get("best_solo_shot_id", "")).zfill(2)
        first_shot_id = str(anchor.get("first_shot_id", "")).zfill(2)
        # 优先取单人镜头帧，回退到初次出现帧
        ref_path = shot_frame_map.get(solo_shot_id, "") or shot_frame_map.get(first_shot_id, "")
        anchor["ref_image_path"] = ref_path
        if solo_shot_id != first_shot_id and ref_path:
            print(f"[modeler] 参考图{i} 使用单人镜头 shot_{solo_shot_id} 作为参考帧")

    # 写入磁盘缓存
    os.makedirs(os.path.dirname(cache_path), exist_ok=True)
    with open(cache_path, "w", encoding="utf-8") as f:
        json.dump(identity_anchors, f, ensure_ascii=False, indent=2)

    return {"identity_anchors": identity_anchors}


def _build_image_inputs(shots: list[ShotData]) -> list[dict]:
    # 每张图片前插入分镜标签，让 LLM 知道哪张图对应哪个分镜
    items = []
    for shot in shots:
        frame_path = shot.get("frame_path", "")
        if not frame_path or not os.path.exists(frame_path):
            print(f"[modeler] 警告：分镜 {shot.get('shot_id')} 首帧不存在: {frame_path}")
            continue
        items.append({"type": "text", "text": f"分镜 {shot['shot_id']}："})
        with open(frame_path, "rb") as f:
            b64 = base64.b64encode(f.read()).decode("utf-8")
        items.append({
            "type": "image_url",
            "image_url": {"url": f"data:image/jpeg;base64,{b64}"},
        })
    return items


def _parse_anchors(raw) -> list[dict]:
    # 从 LLM 原始输出中提取 JSON 数组，非法格式时记录原文并抛出 ModelingError
    # response.content 可能是 list（多模态响应的 content parts），取纯文本部分
    if isinstance(raw, list):
        raw = "".join(
            part.get("text", "") if isinstance(part, dict) else str(part)
            for part in raw
        )
    text = raw.strip()
    # 兼容 LLM 在 JSON 前后附加 markdown 代码块的情况
    if text.startswith("```"):
        lines = text.splitlines()
        text = "\n".join(
            line for line in lines if not line.startswith("```")
        ).strip()

    try:
        data = json.loads(text)
    except json.JSONDecodeError as e:
        raise ModelingError(
            f"Modeler LLM 返回内容无法解析为 JSON。原文：{raw[:200]}"
        ) from e

    if not isinstance(data, list):
        raise ModelingError(
            f"Modeler LLM 返回格式错误，期望 JSON 数组。原文：{raw[:200]}"
        )

    return data
