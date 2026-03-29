"""
文件名: edges.py
所属阶段: 公共模块
作用: 定义 LangGraph 条件边路由逻辑，检测节点异常并短路至 END。

方法/类列表:
    route_or_end(state) — 检查 state["error"]，非空则路由至 END，否则继续
"""

from langgraph.graph import END

from graph.state import AgentState


def route_or_end(state: AgentState) -> str:
    """
    通用条件边路由函数。

    检查 state["error"] 字段：若非空，说明上游节点发生异常，路由至 END 终止流程；
    否则返回 "continue" 继续执行下一节点。

    Args:
        state: LangGraph 共享状态。

    Returns:
        "end" 或 "continue"，由 graph.py 中的 add_conditional_edges 映射至实际节点。
    """
    if state.get("error"):
        return "end"
    return "continue"
