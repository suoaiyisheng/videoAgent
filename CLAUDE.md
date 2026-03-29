# VideoAgent — Claude Code 工作指南

## 项目概述

本项目是一个 LangGraph 驱动的 AI Agent，将输入视频深度解构为分镜，提取角色生物特征，生成符合火山引擎（Volcengine）生产要求的双提示词序列，并驱动模型完成参考主图与复刻视频的生成。

**核心目标：** 确保复刻视频在剧情逻辑、人物特征上与原片高度一致，即便角色发生服装变换、体型演变等状态变化。

---

## 技术栈

| 组件 | 选型 |
|------|------|
| Agent 编排 | LangGraph |
| LLM | Gemini 3 Flash (`gemini-3-flash-preview`, `langchain-google-genai`) |
| 提示词管理 | LangChain Core `ChatPromptTemplate` |
| 场景检测 | PySceneDetect (`scenedetect[opencv]`) |
| 视频处理 | FFmpeg（系统依赖，需在 PATH 中） |
| 视频下载 | yt-dlp（URL 输入时自动调用） |
| 视频生成 | Volcengine API |
| 全链路监控 | LangSmith |
| 对外接口 | REST API |

---

## 目录结构

```
videoAgent/
├── docs/                       # 方案文档与开发规范
├── api/
│   └── server.py               # REST API 入口
├── graph/
│   ├── state.py                # AgentState / ShotData 定义
│   ├── graph.py                # LangGraph 图组装与编译
│   └── edges.py                # 条件边与路由逻辑
├── nodes/
│   ├── splitter.py             # Stage 1：分镜拆解
│   ├── modeler.py              # Stage 2：全局角色建模
│   ├── architect.py            # Stage 3：分镜描述架构师 V4.3
│   └── synthesis.py            # Stage 4：Volcengine 视频生成
├── prompts/
│   ├── modeler_prompt.py       # Modeler ChatPromptTemplate
│   └── architect_prompt.py     # Architect ChatPromptTemplate
├── eval/
│   ├── baseline.py             # 原始故事基线提取
│   └── consistency.py          # 叙事一致性评测器
├── utils/
│   └── trace.py                # LangSmith build_config() 工具
└── main.py                     # CLI 入口
```

---

## Pipeline 数据流

```
输入视频
  │
  ▼  Stage 1: Splitter（PySceneDetect + FFmpeg）
shots[].frame_path / clip_path
  │
  ▼  Stage 2: Modeler（Gemini 批量多模态）
identity_anchors[]
  │
  ▼  Stage 3: Architect V4.3（Gemini 逐分镜）
shots[].image_prompt / video_prompt
  │
  ▼  Stage 4: Synthesis（Volcengine 文生图 → 图生视频）
shots[].ref_image_path / output_video_path
```

**关键约束：** Modeler 对所有首帧一次性批量调用（不逐帧），Architect 逐分镜串行调用。

---

## 共享状态（AgentState）

```python
class ShotData(TypedDict):
    shot_id: str             # 分镜编号，格式 "01"/"02"，由 Splitter 写入
    start_sec: float         # 分镜起始时间（秒），由 Splitter 写入
    end_sec: float           # 分镜结束时间（秒），由 Splitter 写入
    frame_path: str          # 首帧 JPG 本地路径，由 Splitter 写入
    clip_path: str           # 分镜片段 MP4 本地路径，由 Splitter 写入
    image_prompt: str        # 静态首帧提示词，由 Architect 写入
    video_prompt: str        # 动态运镜提示词，由 Architect 写入
    ref_image_path: str      # Volcengine 参考主图路径，由 Synthesis 写入
    output_video_path: str   # Volcengine 复刻视频路径，由 Synthesis 写入

class AgentState(TypedDict):
    task_id: str             # 全链路唯一追踪 ID，格式: vid_rec_YYYY_MM_DD_<hash>
    video_path: str          # 输入视频本地路径
    shots: list[ShotData]    # 分镜列表，贯穿全部 Stage
    identity_anchors: list   # 角色身份锚点表，由 Modeler 写入，Architect 只读
    error: str | None        # 节点异常信息，非空时触发错误路由至 END
```

---

## 编码规范（强制）

完整规范见 `docs/Agent开发规范.md`，核心要点如下：

### 每个 Python 文件必须有文件头

```python
"""
文件名: <filename>.py
所属阶段: Stage <N> — <阶段名> | 公共模块
作用: <一句话说明职责，不超过 50 字>

方法/类列表:
    <function_name>(参数概要) — <做什么>

LangGraph 节点信息（节点文件专用）:
    节点函数: <function_name>
    读取 State: <字段名> — <用途>
    写入 State: <字段名> — <用途>
    上游节点: <node_name> | START
    下游节点: <node_name> | END
"""
```

### 节点函数必须声明 State 读写

```python
def modeler_node(state: AgentState) -> dict:
    """
    Stage 2 节点：...

    读取 State:
        state["shots"] — ...
    写入 State:
        identity_anchors — ...
    """
```

### Prompt 必须通过 ChatPromptTemplate 管理

- 所有 LLM 调用通过 `prompts/` 目录下的 `ChatPromptTemplate` 执行
- 禁止在节点函数内硬编码 Prompt 字符串

### LangSmith trace 必须通过 build_config() 注入

```python
from utils.trace import build_config
config = build_config(state, "modeler")
result = chain.invoke(inputs, config=config)
```

---

## 关键业务规则（修改前必读）

1. **绝对起始帧复刻原则**：`image_prompt` 只能描述分镜第一帧的静态画面，不得出现动作过程。

2. **身份状态解耦**：角色 ID（参考图N）永远不得丢失。状态变化用括号标注：
   - 换装 → `参考图1(换成红色紧身潜水服)`
   - 体型变化 → `参考图1(极度臃肿肥胖版)`

3. **Modeler 忽略可变特征**：只提取瞳色、鼻型、疤痕、面部比例、骨骼结构；忽略服装、发型、胖瘦。

4. **video_prompt 禁用"参考图"字样**：必须改用外貌代词（如"紫色麻花辫女孩"）。

5. **降级策略**：Splitter 过滤后若无有效分镜，自动保留第一个检测结果，不中断流程。

---

## 环境变量

```bash
LANGSMITH_API_KEY=...
GOOGLE_API_KEY=...             # Gemini（Modeler + Architect）
VOLCENGINE_ACCESS_KEY=...
VOLCENGINE_SECRET_KEY=...
```

---

## 输出结构

```
/output/{task_id}/
    frames/
        shot_01_frame.jpg       # 原视频首帧（Stage 1）
    clips/
        shot_01_clip.mp4        # 原视频片段（Stage 1）
    shots/
        shot_01_ref.png         # Volcengine 参考主图（Stage 4）
        shot_01_output.mp4      # Volcengine 复刻视频（Stage 4）
    identity_anchors.json       # 角色身份锚点表（Stage 2）
    prompts.json                # 所有分镜提示词（Stage 3）
```

---

## 待确认事项（开发前需对齐）

- Volcengine 图像生成与视频生成的具体接口（endpoint、请求参数、鉴权方式）
- `scene_threshold` / `min_scene_len` 是否需要针对不同视频类型提供预设配置
- 长视频任务的异步执行方案（当前方案为同步阻塞）
