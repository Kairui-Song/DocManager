"""Planner Agent — 问题分解与规划"""
import json
from loguru import logger
from agent.models import SubQuestion


SYSTEM_PROMPT = """你是一个专业的问题分析专家。你的任务是将用户的复杂问题拆解为多个独立的子问题，以便后续检索和生成更准确的答案。

拆解原则：
1. 每个子问题应聚焦一个具体方面
2. 子问题之间尽量相互独立，避免重叠
3. 覆盖原问题的所有关键信息点
4. 简单问题不需要拆解（直接返回单个子问题）

输出格式：
- topics: 识别到的主题领域列表
- sub_questions: 拆解后的子问题列表，每个包含 question、topic、priority（1=最重要）

示例：
用户问题："公司差旅报销政策是什么？包括交通、住宿和餐饮标准"
topics: ["差旅政策", "交通报销", "住宿标准", "餐饮补贴"]
sub_questions: [
    {"question": "公司员工差旅报销的整体流程和规定是什么？", "topic": "差旅政策", "priority": 1},
    {"question": "公司差旅中交通费用的报销标准是什么？", "topic": "交通报销", "priority": 2},
    {"question": "公司差旅住宿费用的报销上限是多少？", "topic": "住宿标准", "priority": 2},
    {"question": "公司差旅餐饮补贴的标准和额度是多少？", "topic": "餐饮补贴", "priority": 3}
]

请仅输出JSON格式，不要包含其他内容。"""


class PlannerAgent:
    def __init__(self, io_layer):
        self.io_layer = io_layer

    async def plan(self, question: str) -> list:
        try:
            prompt = f"{SYSTEM_PROMPT}\n\n用户问题：{question}"
            response = await self.io_layer.generate(prompt)
            sub_questions = self._parse_response(response, question)
            logger.info(f"Planner分解: {len(sub_questions)}个子问题")
            for sq in sub_questions:
                logger.info(f"  [{sq.priority}] P{sq.id}: {sq.question}")
            return sub_questions
        except Exception as e:
            logger.error(f"Planner失败，降级为单问题模式: {e}")
            return [SubQuestion(id=0, question=question, topic="general", priority=1)]

    def _parse_response(self, response: str, original_question: str) -> list:
        json_str = response.strip()
        if "```" in json_str:
            json_str = json_str.split("```")[1]
            if json_str.startswith("json"):
                json_str = json_str[4:]
        try:
            data = json.loads(json_str)
            items = data.get("sub_questions", [])
            result = []
            for i, item in enumerate(items):
                result.append(SubQuestion(
                    id=i + 1,
                    question=item.get("question", ""),
                    topic=item.get("topic", ""),
                    priority=item.get("priority", 1),
                ))
            return result if result else self._fallback(original_question)
        except json.JSONDecodeError:
            logger.warning("Planner JSON解析失败，使用降级方案")
            return self._fallback(original_question)

    def _fallback(self, question: str) -> list:
        return [SubQuestion(id=0, question=question, topic="general", priority=1)]
