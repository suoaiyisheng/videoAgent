"""
文件名: baseline.py
所属阶段: 公共模块（Eval）
作用: 通过 Gemini 直接读取 YouTube 视频，提取原始故事基线，无需本地文件。

方法/类列表:
    extract_baseline(youtube_url) — 调用 Gemini 提取视频故事主线，返回基线 dict
"""

import json

from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.prompts import ChatPromptTemplate

BASELINE_SYSTEM_PROMPT = (
    "你是一个视频内容分析专家。请观看这段视频，提取其核心故事主线。"
    "只描述主要事件的发生顺序和角色状态变化，不超过200字。"
    '输出格式（JSON）：{"story": "...", "key_events": ["事件1", "事件2", ...]}'
)

baseline_prompt = ChatPromptTemplate.from_messages([
    ("system", BASELINE_SYSTEM_PROMPT),
    ("human", [
        {"type": "text", "text": "请分析这个视频的故事主线："},
        {"type": "image_url", "image_url": {"url": "{youtube_url}"}},
    ]),
])


def extract_baseline(youtube_url: str) -> dict:
    """
    调用 Gemini 直接读取 YouTube 视频，提取原始故事基线。

    Gemini 原生支持传入 YouTube URL 作为视频输入，无需本地下载。
    提取结果作为叙事一致性评测的参照标准。

    Args:
        youtube_url: YouTube 视频 URL（如 https://youtube.com/watch?v=xxx）。

    Returns:
        基线字典，格式：{"story": "...", "key_events": ["事件1", ...]}

    Raises:
        ValueError: LLM 返回内容无法解析为合法 JSON 时抛出。
    """
    llm = ChatGoogleGenerativeAI(model="gemini-3-flash-preview")
    chain = baseline_prompt | llm

    response = chain.invoke({"youtube_url": youtube_url})
    text = response.content.strip()

    if text.startswith("```"):
        lines = text.splitlines()
        text = "\n".join(line for line in lines if not line.startswith("```")).strip()

    try:
        return json.loads(text)
    except json.JSONDecodeError as e:
        raise ValueError(f"Baseline LLM 返回无法解析为 JSON。原文：{text[:200]}") from e
