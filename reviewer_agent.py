"""Reviewer Agent — 答案质量审查"""
from typing import List, Dict, Any
import json
from loguru import logger
from agent.models import ReviewResult


SYSTEM_PROMPT = """你是一位严格的企业知识库答案评审员。你的任务是评估答案的质量，确保回答准确、完整、有用。

评估维度：
1. **准确性** — 答案是否基于参考资料，有无编造或歪曲
2. **完整性** — 是否覆盖了用户问题的所有方面
3. **相关性** — 答案是否直接回应用户问题，有无偏离主题
4. **清晰度** — 回答是否结构清晰、表达专业

评分标准（0-1分）：
- 0.8以上：优秀，可以直接回复用户
- 0.6-0.8：合格，但有改进空间
- 0.6以下：不合格，需要重写

输出格式：
- is_qualified: 是否达标（>=0.6）
- quality_score: 总体评分
- issues: 存在的问题列表
- improvements: 改进建议列表"""


class ReviewerAgent:
    def __init__(self, io_layer):
        self.io_layer = io_layer

    async def review(
        self,
        question: str,
        answer: str,
        documents: List[Dict[str, Any]],
        sub_questions=None,
    ) -> ReviewResult:
        """审查答案质量"""
        sources_summary = ", ".join(set(d.get("source", "") for d in documents[:5]))

        prompt = f"""{SYSTEM_PROMPT}

【用户问题】
{question}

【参考资料来源】
{sources_summary}

【待审查答案】
{answer}

请评估上述答案质量，按JSON格式输出审查结果。"""

        response = await self.io_layer.generate(prompt)
        result = self._parse_review(response)

        status = "PASS" if result.is_qualified else "REJECT"
        logger.info(f"Reviewer审查[{status}]: 评分{result.quality_score:.2f}, 问题{len(result.issues)}项")
        return result

    def _parse_review(self, response: str) -> ReviewResult:
        """解析审查结果"""
        try:
            json_str = response.strip()
            if "```" in json_str:
                json_str = json_str.split("```")[1]
                if json_str.startswith("json"):
                    json_str = json_str[4:]

            data = json.loads(json_str)
            score = float(data.get("quality_score", 0.0))
            return ReviewResult(
                is_qualified=score >= 0.6,
                quality_score=score,
                issues=data.get("issues", []),
                improvements=data.get("improvements", []),
            )
        except Exception as e:
            logger.warning(f"Reviewer解析失败，默认判定为不合格: {e}")
            return ReviewResult(is_qualified=False, quality_score=0.0, issues=["解析失败"], improvements=[])
