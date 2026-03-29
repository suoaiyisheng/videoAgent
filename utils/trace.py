"""
文件名: trace.py
所属阶段: 公共模块
作用: 构建标准 Langfuse trace config，供各节点调用以实现全链路关联。

方法/类列表:
    build_config(state, node_name) — 返回注入了 Langfuse CallbackHandler 的 config 字典
"""

import os
import uuid

from langfuse.langchain import CallbackHandler

from graph.state import AgentState


def build_config(state: AgentState, node_name: str) -> dict:
    """
    构建标准 Langfuse trace config。

    以 task_id 派生的 UUID 作为 trace_id，确保同一任务的所有节点调用在 Langfuse 中
    归属同一 Trace；node_name 写入 metadata 便于按节点过滤。

    Args:
        state:     LangGraph 共享状态，必须包含 task_id。
        node_name: 当前节点名称，用于 metadata.node 与 tags。

    Returns:
        符合 LangChain runnable config 格式的字典（含 callbacks）。
    """
    # Langfuse 要求 trace_id 为 32 位小写十六进制（UUID 格式）
    # 用 uuid5 将 task_id 稳定映射为合法 UUID，保证同一任务 ID 始终映射到同一 trace_id
    trace_id = uuid.uuid5(uuid.NAMESPACE_DNS, state["task_id"]).hex
    handler = CallbackHandler(
        public_key=os.environ.get("LANGFUSE_PUBLIC_KEY", "pk-lf-videoagent-local"),
        trace_context={"trace_id": trace_id},
    )
    return {
        "callbacks": [handler],
        "metadata": {
            "task_id": state["task_id"],
            "node": node_name,
            "pipeline_version": "V4.3",
        },
        "tags": ["videoagent", node_name],
    }
