# VideoAgent 开发规范

**版本：** V1.0
**适用范围：** 本项目全部 Python 源文件
**技术栈：** LangGraph · LangSmith · Gemini 1.5 Pro · PySceneDetect · FFmpeg · Volcengine API

---

## 1. 目录结构

```
videoAgent/
├── docs/
├── api/
│   └── server.py           # REST API 入口 (POST /tasks, GET /tasks/{task_id})
├── graph/
│   ├── state.py            # AgentState / ShotData 定义
│   ├── graph.py            # LangGraph 图组装与编译
│   └── edges.py            # 条件边与路由逻辑
├── nodes/
│   ├── splitter.py         # Stage 1：分镜拆解节点
│   ├── modeler.py          # Stage 2：全局角色建模节点
│   ├── architect.py        # Stage 3：分镜描述架构师节点 (V4.3)
│   └── synthesis.py        # Stage 4：Volcengine 视频生成节点
├── prompts/
│   ├── modeler_prompt.py   # Modeler 的 ChatPromptTemplate
│   └── architect_prompt.py # Architect 的 ChatPromptTemplate
├── eval/
│   ├── baseline.py         # 原始故事基线提取
│   └── consistency.py      # 叙事一致性评测器
├── utils/
│   └── trace.py            # LangSmith config 构建工具
└── main.py                 # CLI 入口
```

---

## 2. 文件头规范

每个 Python 文件**必须**以标准文件头开始：

```python
"""
文件名: <filename>.py
所属阶段: Stage <N> — <阶段名> | 公共模块
作用: <一句话说明本文件的单一职责，不超过 50 字>

方法/类列表:
    <ClassName.method_name>(参数概要) — <做什么，不写怎么做>
    <function_name>(参数概要)         — <同上>
    ...

LangGraph 节点信息（节点文件专用）:
    节点函数: <function_name>
    读取 State: <字段名> — <用途>
    写入 State: <字段名> — <用途>
    上游节点: <node_name> | START
    下游节点: <node_name> | END
"""
```

### 示例：节点文件

```python
"""
文件名: modeler.py
所属阶段: Stage 2 — 全局角色建模
作用: 对所有分镜首帧一次性批量建模，提取跨状态演变的角色生物特征锚点表。

方法/类列表:
    modeler_node(state)        — LangGraph 节点入口，调用 Gemini 完成角色建模
    _build_image_inputs(shots) — 将 ShotData 列表转换为 Gemini 多模态输入格式
    _parse_anchors(raw)        — 解析 LLM 输出的 JSON，返回 identity_anchors 列表

LangGraph 节点信息:
    节点函数: modeler_node
    读取 State: shots.frame_path — 各分镜首帧本地路径
    写入 State: identity_anchors — 角色生物特征锚点表 (List[dict])
    上游节点: splitter_node
    下游节点: architect_node
"""
```

### 示例：非节点文件

```python
"""
文件名: state.py
所属阶段: 公共模块
作用: 定义 LangGraph 共享状态结构 AgentState 与 ShotData。

方法/类列表:
    ShotData  — 单个分镜的全生命周期数据结构
    AgentState — 贯穿四个 Stage 的顶层状态
"""
```

---

## 3. 方法注释规范

### 3.1 公开方法 — 必须写 docstring

```python
def modeler_node(state: AgentState) -> dict:
    """
    Stage 2 节点：对全部分镜首帧进行一次性批量角色建模。

    将所有 ShotData.frame_path 对应的首帧图片拼装为多模态输入，
    调用 Gemini 1.5 Pro 提取跨状态的角色生物特征，忽略服装/发型/体型变化，
    聚焦于瞳色、鼻型、疤痕、面部比例等不变特征。

    Args:
        state: LangGraph 共享状态，必须包含已填充 frame_path 的 shots 列表。

    Returns:
        增量 State 字典：{"identity_anchors": List[dict]}
        每个 dict 格式：{"id": "参考图N", "bio_features": "...", "initial_state": "..."}

    Raises:
        ModelingError: LLM 返回内容无法解析为合法 JSON 时抛出。
    """
```

### 3.2 私有方法 — 单行注释说明意图

```python
def _build_image_inputs(shots: list[ShotData]) -> list[dict]:
    # 将本地 frame_path 编码为 base64 data URI，供 Gemini 多模态接口消费
    ...

def _parse_anchors(raw: str) -> list[dict]:
    # 从 LLM 原始输出中提取 JSON 数组，非法格式时记录原文并抛出 ModelingError
    ...
```

### 3.3 LangGraph 节点函数 — 额外标注 State 字段读写

所有节点函数除常规 docstring 外，**必须**在 Args 块中明确列出读取与写入的 State 字段：

```python
def architect_node(state: AgentState) -> dict:
    """
    Stage 3 节点：为每个分镜生成双提示词（Image Prompt + Video Prompt）。

    读取 State:
        state["shots"]             — 含首帧路径的分镜列表
        state["identity_anchors"]  — Stage 2 输出的角色身份锚点表

    写入 State（追加到各 ShotData）:
        shot["image_prompt"]  — 静态首帧描述，供 Volcengine 文生图使用
        shot["video_prompt"]  — 动态运镜描述，供 Volcengine 图生视频使用

    Args:
        state: LangGraph 共享状态。

    Returns:
        增量 State 字典：{"shots": List[ShotData]}（image_prompt/video_prompt 已填充）
    """
```

---

## 4. State 字段注释规范

`state.py` 中每个字段**必须**带行内注释，说明由哪个 Stage 写入、字段语义：

```python
class ShotData(TypedDict):
    shot_id: str             # 分镜编号，格式 "01"/"02"，由 Splitter 写入
    start_sec: float         # 分镜起始时间（秒），由 Splitter 写入
    end_sec: float           # 分镜结束时间（秒），由 Splitter 写入
    frame_path: str          # 首帧 JPG 本地路径，由 Splitter 写入
    clip_path: str           # 分镜片段 MP4 本地路径，由 Splitter 写入
    image_prompt: str        # 静态首帧提示词，由 Architect 写入
    video_prompt: str        # 动态运镜提示词，由 Architect 写入
    ref_image_path: str      # Volcengine 生成的参考主图路径，由 Synthesis 写入
    output_video_path: str   # Volcengine 生成的复刻视频路径，由 Synthesis 写入

class AgentState(TypedDict):
    task_id: str             # 全链路唯一追踪 ID，格式: vid_rec_YYYY_MM_DD_<hash>
    video_path: str          # 输入视频本地路径
    shots: list[ShotData]    # 分镜列表，贯穿全部 Stage
    identity_anchors: list   # 角色身份锚点表，由 Modeler 写入，Architect 只读
    error: str | None        # 节点异常信息，非空时触发错误路由至 END
```

---

## 5. Prompt 管理规范

所有 LLM 调用**必须**通过 `ChatPromptTemplate` 管理，禁止在节点函数中硬编码字符串拼接：

```python
# prompts/modeler_prompt.py — 正确做法
from langchain_core.prompts import ChatPromptTemplate

MODELER_SYSTEM_PROMPT = """..."""   # System Prompt 以模块级常量定义

modeler_prompt = ChatPromptTemplate.from_messages([
    ("system", MODELER_SYSTEM_PROMPT),
    ("human", [...])                 # 图片列表在调用时动态注入
])
```

> 使用 `ChatPromptTemplate` 的目的：Prompt 版本变更可直接在 LangSmith Playground 调试和对比，无需重跑完整 pipeline。

---

## 6. LangSmith Trace 规范

每个节点**必须**调用 `utils/trace.py` 中的工具函数构建 config，不得手动拼装：

```python
# utils/trace.py
def build_config(state: AgentState, node_name: str) -> dict:
    # 构建标准 LangSmith trace config，注入 task_id 实现全链路关联
    return {
        "configurable": {"thread_id": state["task_id"]},
        "metadata": {
            "task_id": state["task_id"],
            "node": node_name,
            "pipeline_version": "V4.3",
        },
        "tags": ["videoagent", node_name],
    }
```

节点内使用方式：

```python
config = build_config(state, "modeler")
result = chain.invoke(inputs, config=config)
```

---

## 7. 禁止事项

| 禁止 | 原因 |
|------|------|
| 文件头缺失或字段不完整 | 无法快速定位节点职责与数据流向 |
| 公开方法无 docstring | 多节点共享 State，接口语义必须显式 |
| 节点函数未声明读写 State 字段 | 数据流向不可追踪，调试困难 |
| 在节点函数中硬编码 Prompt 字符串 | 绕过 LangSmith Playground，无法版本对比 |
| 直接拼装 LangSmith config 字典 | config 格式分散，`task_id` 可能不一致 |
| ShotData 字段无行内注释 | 字段归属 Stage 不明，协作时易误写 |

---

## 8. 合规自查清单

新增或修改文件前，确认以下三点：

- [ ] 文件头包含：所属阶段、作用、方法列表；节点文件额外包含读写 State 与上下游节点
- [ ] 所有 `def` 公开方法有完整 docstring（含 Args / Returns / Raises）；节点函数额外标注读写 State 字段
- [ ] LLM 调用通过 `ChatPromptTemplate`，节点 trace 通过 `build_config()` 注入
