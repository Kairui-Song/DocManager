"""Orchestrator — 四Agent协调调度器"""
from typing import Dict, Any, AsyncIterator
from loguru import logger
from agent.models import AgentPipelineState
from agent.planner_agent import PlannerAgent
from agent.search_agent import SearchAgent
from agent.writer_agent import WriterAgent
from agent.reviewer_agent import ReviewerAgent

AGENT_META = {
    "planner": {"name": "规划智能体", "icon": "📋", "role": "拆解问题"},
    "search": {"name": "检索智能体", "icon": "🔍", "role": "检索文档"},
    "writer": {"name": "写作智能体", "icon": "✍️", "role": "生成答案"},
    "reviewer": {"name": "评审智能体", "icon": "✅", "role": "质量审查"},
}


class Orchestrator:
    def __init__(self, io_layer, document_processor):
        self.io_layer = io_layer
        self.state = AgentPipelineState()
        self.planner = PlannerAgent(io_layer)
        self.search = SearchAgent(document_processor)
        self.writer = WriterAgent(io_layer)
        self.reviewer = ReviewerAgent(io_layer)

    async def run(self, question: str) -> Dict[str, Any]:
        """运行完整的四Agent流水线（非流式）"""
        result = None
        async for event in self.run_events(question):
            if event["type"] == "complete":
                result = event["data"]
        return result or self._build_final_result()

    async def run_events(self, question: str) -> AsyncIterator[Dict[str, Any]]:
        """流式输出四Agent协作过程"""
        self.state = AgentPipelineState()
        self.state.original_question = question
        self.state.intermediate_steps = [f"开始处理问题: {question}"]
        max_retries = self.state.max_iterations
        current_question = question

        yield {"type": "pipeline_start", "question": question, "agents": list(AGENT_META.keys())}

        for iteration in range(max_retries):
            self.state.iterations = iteration + 1
            if iteration > 0:
                yield {
                    "type": "iteration",
                    "iteration": iteration + 1,
                    "max": max_retries,
                }

            # Step 1: Planner
            yield self._agent_event("planner", "start")
            sub_questions = await self.planner.plan(current_question)
            self.state.sub_questions = sub_questions
            step = f"拆解为 {len(sub_questions)} 个子问题"
            self.state.intermediate_steps.append(f"Planner: {step}")
            yield self._agent_event(
                "planner",
                "done",
                message=step,
                detail=[{"id": sq.id, "question": sq.question, "topic": sq.topic} for sq in sub_questions],
            )

            # Step 2: Search
            yield self._agent_event("search", "start")
            docs = await self.search.multi_query_search(sub_questions)
            self.state.retrieved_docs = docs
            step = f"检索到 {len(docs)} 个文档片段"
            self.state.intermediate_steps.append(f"Search: {step}")
            yield self._agent_event(
                "search",
                "done",
                message=step,
                detail=[{"source": d.get("source", ""), "preview": d.get("content", "")[:120]} for d in docs[:5]],
            )

            # Step 3: Writer
            yield self._agent_event("writer", "start")
            sub_q_map = {sq.id: sq.question for sq in sub_questions}
            draft, _ = await self.writer.generate_answer(current_question, docs, sub_q_map)
            self.state.draft_answer = draft.answer
            step = f"生成 {len(draft.answer)} 字答案"
            self.state.intermediate_steps.append(f"Writer: {step}")
            yield self._agent_event("writer", "done", message=step)

            # Step 4: Reviewer
            yield self._agent_event("reviewer", "start")
            review = await self.reviewer.review(
                current_question, draft.answer, docs, sub_questions
            )
            self.state.review_result = review
            qualified = review.is_qualified
            step = f"评分 {review.quality_score:.2f}，{'通过' if qualified else '需改进'}"
            self.state.intermediate_steps.append(f"Reviewer: {step}")
            yield self._agent_event(
                "reviewer",
                "done",
                message=step,
                detail={"score": review.quality_score, "qualified": qualified, "issues": review.issues[:3]},
            )

            if qualified:
                break

            improvements = review.improvements[:3]
            current_question += "\n\n【改进建议】" + "；".join(improvements)
            yield {"type": "retry", "improvements": improvements}

        final = self._build_final_result()
        yield {"type": "answer", "content": final["answer"]}
        yield {"type": "complete", "data": final}

    def _agent_event(self, agent_id: str, status: str, **extra) -> Dict[str, Any]:
        meta = AGENT_META.get(agent_id, {})
        return {
            "type": "agent",
            "agent": agent_id,
            "status": status,
            "name": meta.get("name", agent_id),
            "icon": meta.get("icon", "🤖"),
            "role": meta.get("role", ""),
            **extra,
        }

    def _build_final_result(self) -> Dict[str, Any]:
        sources = list(
            set(d.get("source", "Unknown") for d in self.state.retrieved_docs[:5])
        )
        return {
            "answer": self.state.draft_answer,
            "confidence": self.state.review_result.quality_score if self.state.review_result else 0.0,
            "sources": sources,
            "intermediate_steps": self.state.intermediate_steps,
            "iterations": self.state.iterations,
            "sub_questions": [
                {"id": sq.id, "question": sq.question, "topic": sq.topic}
                for sq in self.state.sub_questions
            ],
        }
