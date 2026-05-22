"""Writer Agent — 答案生成"""
from typing import List, Dict, Any, Optional
import json
from loguru import logger
from agent.models import DraftAnswer


SYSTEM_PROMPT = """你是一个专业的企业知识库问答专家。请基于检索到的参考资料回答用户问题。

要求：
1. 严格基于提供的参考资料，不要编造信息
2. 如果参考资料不足以回答问题，诚实说明哪些信息缺失
3. 回答要结构化、条理清晰，使用Markdown格式
4. 引用具体的文档来源（文件名）
5. 语言专业、准确、简洁

输出格式：
- answer: 完整回答内容
- covered_sub_questions: 已覆盖的子问题编号列表
- missing_info: 资料中缺失的信息描述列表"""


class WriterAgent:
    def __init__(self, io_layer):
        self.io_layer = io_layer

    async def generate_answer(
        self,
        question: str,
        documents: List[Dict[str, Any]],
        sub_question_map: Dict[int, str] = None,
    ) -> tuple:
        """基于检索结果生成答案

        Returns: (DraftAnswer, context_text)
        """
        context = self._build_context(documents)
        history = ""  # Writer不依赖对话历史，保持每次回答独立

        prompt = f"""{SYSTEM_PROMPT}

【子问题映射】
{sub_question_map or {}}

【参考资料】
{context}

【用户问题】
{question}

{'【对话历史】\n' + history if history else ''}

请基于上述资料生成完整回答，并按指定JSON格式输出。"""

        response = await self.io_layer.generate(prompt)
        draft = self._parse_draft(response)
        logger.info(f"Writer生成: 覆盖{len(draft.covered_sub_questions)}个子问题, 缺失{len(draft.missing_info)}项")
        return draft, context

    def _build_context(self, documents: List[Dict[str, Any]]) -> str:
        """将文档列表格式化为上下文文本"""
        parts = []
        for i, doc in enumerate(documents[:10], 1):  # 最多取10个片段
            content = doc["content"][:800] if len(doc["content"]) > 800 else doc["content"]
            source = doc.get("source", "未知文档")
            parts.append(f"[{i}] 来源：《{source}》\n{content}")
        return "\n\n".join(parts) if parts else "无可用参考资料。"

    def _parse_draft(self, response: str) -> DraftAnswer:
        """解析草稿响应"""
        try:
            json_str = response.strip()
            if "```" in json_str:
                json_str = json_str.split("```")[1]
                if json_str.startswith("json"):
                    json_str = json_str[4:]

            data = json.loads(json_str)
            return DraftAnswer(
                answer=data.get("answer", response),
                covered_sub_questions=data.get("covered_sub_questions", []),
                missing_info=data.get("missing_info", []),
            )
        except (json.JSONDecodeError, ValueError):
            logger.warning("Writer JSON解析失败，返回原始响应")
            return DraftAnswer(answer=response, covered_sub_questions=[], missing_info=[])
