"""
文件名: consistency.py
所属阶段: 公共模块（Eval）
作用: 基于 LangSmith Evaluate 框架，评测 image_prompt 序列与原始故事的叙事一致性。

方法/类列表:
    narrative_consistency_evaluator(run, example) — LangSmith 评测器，返回归一化评分
    run_evaluation(pipeline_fn, dataset_name)      — 接入 LangSmith evaluate() 执行评测
"""

import json

from langchain_core.prompts import ChatPromptTemplate
from langchain_google_genai import ChatGoogleGenerativeAI
from langsmith.evaluation import evaluate

CONSISTENCY_SYSTEM_PROMPT = """你是一个视频叙事一致性评审专家。
判断：根据【重建故事】能否忠实还原【原始故事主线】。

评分标准（1-5分）：
5分：核心事件、角色状态变化、场景顺序完全一致
4分：主线一致，1-2处细节缺失
3分：主线基本可辨，但有明显遗漏或顺序错乱
2分：只还原了部分片段，整体故事不完整
1分：无法从提示词中识别原始故事

输出格式（JSON）：
{"score": 1-5, "reason": "简短说明", "missing": ["缺失的关键情节"]}"""

consistency_eval_prompt = ChatPromptTemplate.from_messages([
    ("system", CONSISTENCY_SYSTEM_PROMPT),
    ("human",
     "【原始故事主线】\n{baseline_story}\n\n"
     "【从 Image Prompt 重建的故事】\n{reconstructed_story}"),
])


def narrative_consistency_evaluator(run, example) -> dict:
    """
    LangSmith 叙事一致性评测器。

    从 run.outputs 中取出 image_prompts 列表，拼装重建故事，
    与 example.outputs["baseline_story"] 对比，由 Gemini 打分。

    Args:
        run:     LangSmith Run 对象，outputs 须包含 image_prompts: List[str]。
        example: LangSmith Example 对象，outputs 须包含 baseline_story: str。

    Returns:
        {"key": "narrative_consistency", "score": 0.0-1.0, "comment": str, "missing_events": list}
    """
    baseline = example.outputs.get("baseline_story", "")
    prompts: list[str] = run.outputs.get("image_prompts", [])
    reconstructed = "\n".join(
        f"分镜{i + 1}：{p}" for i, p in enumerate(prompts)
    )

    llm = ChatGoogleGenerativeAI(model="gemini-3-flash-preview")
    chain = consistency_eval_prompt | llm

    response = chain.invoke({
        "baseline_story": baseline,
        "reconstructed_story": reconstructed,
    })

    text = response.content.strip()
    if text.startswith("```"):
        lines = text.splitlines()
        text = "\n".join(line for line in lines if not line.startswith("```")).strip()

    parsed = json.loads(text)
    return {
        "key": "narrative_consistency",
        "score": parsed["score"] / 5,   # 归一化到 0-1
        "comment": parsed.get("reason", ""),
        "missing_events": parsed.get("missing", []),
    }


def run_evaluation(pipeline_fn, dataset_name: str = "architect_eval_v1"):
    """
    接入 LangSmith evaluate() 执行叙事一致性评测。

    Args:
        pipeline_fn:  被评测的链路函数（输入 youtube_url，输出 image_prompts）。
        dataset_name: LangSmith Dataset 名称（需预先在 LangSmith 中创建）。

    Returns:
        LangSmith EvaluationResults 对象。
    """
    return evaluate(
        pipeline_fn,
        data=dataset_name,
        evaluators=[narrative_consistency_evaluator],
        experiment_prefix="narrative_consistency",
    )
