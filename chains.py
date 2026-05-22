from typing import Dict, Any, Optional, List
from langchain_core.runnables import RunnablePassthrough
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from loguru import logger
from pathlib import Path

class RAGChains:
    def __init__(self, io_layer, document_processor, memory_manager):
        self.io_layer = io_layer
        self.document_processor = document_processor
        self.memory_manager = memory_manager
        self._setup_prompts()

    def _setup_prompts(self):
        # 改进的问答模板
        self.qa_prompt = ChatPromptTemplate.from_messages([
            ("system", """你是一个专业的企业知识库助手。请基于以下【参考资料】回答问题。

    【参考资料】
    {context}

    【回答要求】
    1. 必须基于参考资料回答，不要编造信息
    2. 如果参考资料中没有相关信息，明确说"未找到相关信息"
    3. 回答要准确、具体、专业
    4. 引用具体的来源
    5. 如果问题需要分点回答，使用编号列表
    6. 用中文回答

    【用户问题】
    {question}

    请回答："""),
            MessagesPlaceholder(variable_name="history"),
        ])

    async def retrieval_qa_chain(self, question: str, session_id: str) -> Dict[str, Any]:
        # 1. 获取历史记忆
        history = await self.memory_manager.get_history(session_id)

        # 2. 查询改写（提取关键词）
        rewritten_question = await self._rewrite_query(question)
        logger.info(f"原始问题: {question}")
        logger.info(f"改写后: {rewritten_question}")

        # 3. 检索相关文档（增加检索数量）
        retrieved_docs = await self.document_processor.hybrid_search(
            rewritten_question,
            top_k=8  # 从5增加到8
        )

        # 4. 如果没有检索到结果
        if not retrieved_docs:
            return {
                "answer": "未找到相关信息，请尝试重新描述问题。",
                "confidence": 0.0,
                "sources": []
            }

        # 5. 构建更丰富的上下文
        context = self._format_context_enhanced(retrieved_docs)

        # 6. 构建包含历史的提示
        history_text = await self.memory_manager.get_history_text(session_id, limit=3)

        full_prompt = f"""基于以下参考资料回答问题。

    参考资料：
    {context}

    对话历史：
    {history_text}

    用户问题：{question}

    请基于参考资料回答（如果没有相关信息，请明确告知）："""

        # 7. 调用LLM生成答案
        answer = await self.io_layer.generate(full_prompt)

        # 8. 保存记忆
        await self.memory_manager.add_interaction(session_id, question, answer)

        return {
            "answer": answer,
            "confidence": self._calculate_confidence(retrieved_docs),
            "sources": list(set([doc.metadata.get('source', 'Unknown') for doc in retrieved_docs])),
        }

    def _format_context_enhanced(self, documents: List) -> str:
        """增强的上下文格式化"""
        context_parts = []
        for i, doc in enumerate(documents, 1):
            source = Path(doc.metadata.get('source', '未知')).stem
            content = doc.page_content
            # 限制每个片段长度
            if len(content) > 800:
                content = content[:800] + "..."
            context_parts.append(f"[{i}] 来源：《{source}》\n{content}\n")

        return "\n".join(context_parts)

    async def _rewrite_query(self, question: str) -> str:
        """查询改写，提取关键词"""
        prompt = f"""从以下问题中提取3-5个关键词，用空格分隔。
    问题：{question}
    只输出关键词："""

        keywords = await self.io_layer.generate(prompt)
        # 如果改写失败，返回原问题
        if len(keywords) < 5:
            return question
        return keywords.strip()
