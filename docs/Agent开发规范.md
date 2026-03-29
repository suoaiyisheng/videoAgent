# videoAgent 开发规范

> 适用范围：本项目所有 Python 源文件
> 技术栈：LangGraph · LangSmith · Python 3.11+

---

## 一、文件头规范

每个 Python 文件 **必须** 以标准文件头开始，格式如下：

```python
"""
文件名: <filename>.py
作用: <一句话说明本文件的职责边界，不超过 50 字>

方法列表:
    <ClassName.method_name> — <方法的抽象描述，说明"做什么"而非"怎么做">
    <function_name>         — <同上>
    ...

依赖节点 (LangGraph):
    上游: <node_name> | 无
    下游: <node_name> | 无
"""
```

### 示例

```python
"""
文件名: modeler.py
作用: 全局角色建模节点，从分镜首帧中提取跨状态的角色生物特征锚点。

方法列表:
    Modeler.run          — 接收首帧图像列表，输出角色生物特征表 (JSON)
    Modeler.parse_output — 将 LLM 原始响应解析为结构化 CharacterProfile 对象
    build_modeler_chain  — 组装 Modeler 的 LangChain Runnable 链

依赖节点 (LangGraph):
    上游: frame_extractor
    下游: architect
"""
```

---

## 二、方法注释规范

### 2.1 公开方法 — 必须写 docstring

```python
def run(self, frames: list[ImageFrame]) -> list[CharacterProfile]:
    """
    对输入的首帧图像序列进行角色建模。

    Args:
        frames: 有序的分镜首帧图像列表，每帧对应一个分镜。

    Returns:
        CharacterProfile 列表，每个对象包含角色 ID 及生物特征描述。

    Raises:
        ModelingError: 当 LLM 返回无法解析的响应时抛出。
    """
```

### 2.2 私有/内部方法 — 写单行注释说明意图

```python
def _normalize_bio_features(self, raw: str) -> str:
    # 去除 LLM 输出中的冗余状态描述词，保留骨骼/面部比例等不变特征
    ...
```

### 2.3 LangGraph 节点函数 — 额外标注 State 字段读写

```python
def architect_node(state: GraphState) -> dict:
    """
    分镜描述架构师节点 (Architect V4.3)。

    读取 State:
        state.character_profiles — 角色生物特征表
        state.raw_frames         — 原始分镜帧序列

    写入 State:
        image_prompts  — 各分镜的静态首帧描述提示词
        video_prompts  — 各分镜的动态运镜描述提示词

    Args:
        state: LangGraph 共享状态对象。

    Returns:
        包含 image_prompts 和 video_prompts 的增量 State 字典。
    """
```

---

## 三、State 定义规范

所有 `GraphState` 字段必须带类型注解和行内注释：

```python
class GraphState(TypedDict):
    task_id: str                        # 全链路唯一追踪 ID，格式: vid_rec_YYYY_MM_DD
    raw_frames: list[ImageFrame]        # 原始分镜首帧，由 frame_extractor 写入
    character_profiles: list[CharacterProfile]  # 角色生物特征表，由 modeler 写入
    image_prompts: list[str]            # 静态首帧提示词序列，由 architect 写入
    video_prompts: list[str]            # 动态运镜提示词序列，由 architect 写入
    error: str | None                   # 节点异常信息，非空时触发错误路由
```

---

## 四、LangSmith Trace 规范

每个节点执行时 **必须** 注入标准 metadata，确保全链路可追踪：

```python
config = {
    "configurable": {"thread_id": state["task_id"]},
    "metadata": {
        "task_id": state["task_id"],
        "node": "<当前节点名>",
        "pipeline_version": "V4.3",
    },
    "tags": ["<节点名>", "videoAgent"],
}
```

---

## 五、目录结构约定

```
videoAgent/
├── docs/                   # 文档
├── graph/
│   ├── state.py            # GraphState 定义
│   ├── graph.py            # LangGraph 图组装入口
│   └── edges.py            # 条件边逻辑
├── nodes/
│   ├── frame_extractor.py  # 视频分帧节点
│   ├── modeler.py          # 全局角色建模节点
│   └── architect.py        # 分镜描述架构师节点
├── models/
│   └── schemas.py          # Pydantic 数据模型 (ImageFrame, CharacterProfile 等)
├── utils/
│   └── trace.py            # LangSmith trace 工具函数
└── main.py                 # 程序入口
```

---

## 六、禁止事项

| 禁止 | 原因 |
|------|------|
| 文件头缺失或不完整 | 无法快速定位节点职责 |
| 公开方法无 docstring | 阻碍 LangGraph 图的可维护性 |
| State 字段无注释 | 多节点共享状态，字段语义必须明确 |
| 节点函数未声明读写字段 | 无法追踪数据流向，难以调试 |
| 硬编码 LLM 响应格式 | 提示词变更会静默破坏解析逻辑 |

---

## 七、合规检查示例

新增一个节点文件时，自查以下三点：

- [ ] 文件头包含"作用 + 方法列表 + 依赖节点"
- [ ] 所有 `def` 公开方法有 docstring（含 Args / Returns / Raises）
- [ ] LangGraph 节点函数标注了读写的 State 字段
