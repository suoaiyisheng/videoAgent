"""
文件名: modeler_prompt.py
所属阶段: Stage 2 — 全局角色建模
作用: 定义 Modeler 节点使用的 ChatPromptTemplate，管理角色生物特征提取提示词。

方法/类列表:
    MODELER_SYSTEM_PROMPT — 系统提示词常量（视觉法医专家角色）
    modeler_prompt        — ChatPromptTemplate 实例，human 部分动态注入图片列表
"""

from langchain_core.prompts import ChatPromptTemplate

MODELER_SYSTEM_PROMPT = """你是视觉法医专家。你的任务是从一系列分镜首帧中提取"角色生物特征表"。

核心指令：
1. 忽略服装、发型、胖瘦的变化。
2. 聚焦于：瞳色、鼻型、疤痕、面部比例、骨骼结构。
3. 定义 ID 格式：参考图[N]（N 为角色发现顺序的序号，从 1 开始依次递增）。
4. 同一角色在多帧中出现时，只记录一次，按发现先后顺序编号。
5. 必须判断每个角色的性别（男 / 女 / 未知）。
6. first_shot_id 填写该角色初次出现的分镜序号（两位数字字符串，如 "01"）。
7. best_solo_shot_id（重要）：在所有出现该角色的分镜中，优先选取画面内**仅有该角色一人**、正面/半身/面部清晰的分镜序号；
   若无单人镜头，则选人数最少且该角色最突出的镜头；若所有镜头均为群像则填与 first_shot_id 相同的值。
8. 输出严格遵循以下 JSON 数组格式，不要输出其他内容。

输出格式：
[
  {
    "id": "参考图1",
    "gender": "女",
    "bio_features": "棕色瞳孔，鼻梁高挺，左颊有一道2cm疤痕，面部轮廓方正，颧骨突出",
    "initial_state": "短发，运动装，身材匀称",
    "first_shot_id": "01",
    "best_solo_shot_id": "03"
  }
]"""

# human 部分中的图片列表在运行时由 modeler_node 动态构造后直接调用 llm，
# 此处提供仅含文本占位符的基础模板，供 LangSmith Playground 调试使用。
modeler_prompt = ChatPromptTemplate.from_messages([
    ("system", MODELER_SYSTEM_PROMPT),
    ("human", "以下是本次视频的所有分镜首帧，请提取角色生物特征表：\n{frames_description}"),
])
