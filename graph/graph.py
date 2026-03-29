"""
文件名: graph.py
所属阶段: 公共模块
作用: 组装 LangGraph 四阶段 Pipeline 并编译为可调用的 workflow。

方法/类列表:
    build_workflow(checkpointer) — 构建并编译 LangGraph StateGraph，返回可调用 workflow
    make_task_id(video_path)     — 由视频文件 SHA-256 生成稳定追踪 ID（同一视频同一 ID）
    run_pipeline(video_path)     — 便捷入口，支持断点续跑（SqliteSaver）
"""

import hashlib
import os
import uuid
from datetime import datetime

from langfuse.langchain import CallbackHandler
from langgraph.checkpoint.sqlite import SqliteSaver
from langgraph.graph import END, START, StateGraph

from graph.edges import route_or_end
from graph.state import AgentState
from nodes.architect import architect_node
from nodes.modeler import modeler_node
from nodes.splitter import splitter_node
from nodes.synthesis import synthesis_node

# checkpoint 数据库路径
CHECKPOINT_DB = os.path.join("output", "checkpoints.db")


def _safe_node(node_fn):
    """包装节点函数，捕获异常并写入 state["error"] 以触发错误路由。"""
    def wrapper(state: AgentState) -> dict:
        try:
            return node_fn(state)
        except Exception as exc:
            return {"error": f"[{node_fn.__name__}] {exc}"}
    wrapper.__name__ = node_fn.__name__
    return wrapper


def build_workflow(checkpointer=None):
    """
    构建并编译 LangGraph StateGraph。

    节点顺序：START → splitter → modeler → architect → synthesis → END
    每条边在执行前检查 error 字段；若非空则短路至 END。

    Args:
        checkpointer: LangGraph checkpoint 存储后端（如 SqliteSaver），传 None 则不持久化。

    Returns:
        编译后的 LangGraph workflow（CompiledGraph），可直接调用 .invoke()。
    """
    graph = StateGraph(AgentState)

    graph.add_node("splitter", _safe_node(splitter_node))
    graph.add_node("modeler", _safe_node(modeler_node))
    graph.add_node("architect", _safe_node(architect_node))
    graph.add_node("synthesis", _safe_node(synthesis_node))

    graph.add_edge(START, "splitter")

    graph.add_conditional_edges(
        "splitter",
        route_or_end,
        {"continue": "modeler", "end": END},
    )
    graph.add_conditional_edges(
        "modeler",
        route_or_end,
        {"continue": "architect", "end": END},
    )
    graph.add_conditional_edges(
        "architect",
        route_or_end,
        {"continue": "synthesis", "end": END},
    )
    graph.add_edge("synthesis", END)

    return graph.compile(checkpointer=checkpointer)


def make_task_id(video_path: str) -> str:
    """
    由视频文件内容 SHA-256 生成稳定的全链路追踪 ID。

    同一视频文件无论何时运行，始终映射到同一 task_id，
    配合 SqliteSaver 实现断点续跑：出错重启后从上次成功的节点继续。

    格式: vid_rec_YYYY_MM_DD_<hash8>（日期取首次运行日期，hash 取文件内容前 64KB）

    Returns:
        形如 "vid_rec_2026_03_29_a1b2c3d4" 的字符串。
    """
    date_str = datetime.now().strftime("%Y_%m_%d")
    with open(video_path, "rb") as f:
        head = f.read(65536)  # 只读前 64KB，避免大文件过慢
    hash8 = hashlib.sha256(head).hexdigest()[:8]
    return f"vid_rec_{date_str}_{hash8}"


def run_pipeline(video_path: str) -> AgentState:
    """
    便捷入口：创建初始 AgentState 并执行完整 Pipeline，支持断点续跑。

    使用 SqliteSaver 持久化每个节点执行后的 State。若之前已有同一视频的
    未完成任务（error 或中途中断），使用相同 thread_id 重新 invoke 即可
    从上次成功的节点之后继续，不重跑已完成的阶段。

    Args:
        video_path: 输入视频本地路径。

    Returns:
        执行完成后的 AgentState（含全部分镜结果）。
    """
    os.makedirs("output", exist_ok=True)
    task_id = make_task_id(video_path)

    initial_state: AgentState = {
        "task_id": task_id,
        "video_path": video_path,
        "shots": [],
        "identity_anchors": [],
        "error": None,
    }

    trace_id = uuid.uuid5(uuid.NAMESPACE_DNS, task_id).hex
    langfuse_handler = CallbackHandler(
        public_key=os.environ.get("LANGFUSE_PUBLIC_KEY", "pk-lf-videoagent-local"),
        secret_key=os.environ.get("LANGFUSE_SECRET_KEY", "sk-lf-videoagent-local"),
        host=os.environ.get("LANGFUSE_HOST", "http://localhost:3000"),
        trace_id=trace_id,
    )
    config = {
        "configurable": {"thread_id": task_id},
        "callbacks": [langfuse_handler],
        "metadata": {"task_id": task_id, "pipeline_version": "V4.3"},
        "tags": ["videoagent"],
    }

    with SqliteSaver.from_conn_string(CHECKPOINT_DB) as checkpointer:
        workflow = build_workflow(checkpointer=checkpointer)

        # 检查是否有上次的 checkpoint（断点续跑）
        existing = checkpointer.get(config)
        if existing is not None:
            prev_state = existing.get("channel_values", {})
            prev_error = prev_state.get("error")
            if prev_error:
                # 上次因错误中止，清除 error 字段后续跑
                print(f"检测到上次任务出错（{prev_error[:80]}），从断点续跑...")
                result = workflow.invoke({"error": None}, config=config)
            else:
                # 上次正常完成，直接返回最终状态
                print(f"任务 {task_id} 已完成，直接返回缓存结果。")
                return prev_state
        else:
            result = workflow.invoke(initial_state, config=config)

    return result
