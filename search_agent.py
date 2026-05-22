"""Search Agent — 文档检索"""
import asyncio
from typing import List, Dict, Any
from loguru import logger
from agent.models import SubQuestion


class SearchAgent:
    def __init__(self, document_processor):
        self.doc_processor = document_processor

    async def search(self, question: str, top_k: int = 5) -> List[Dict[str, Any]]:
        """针对一个问题进行混合搜索"""
        try:
            docs = await self.doc_processor.hybrid_search(question, top_k=top_k)
            results = []
            for doc in docs:
                results.append({
                    "content": doc.page_content,
                    "source": doc.metadata.get("source", "Unknown"),
                    "relevance_score": getattr(doc, "score", 0.0),
                    "metadata": doc.metadata,
                })
            logger.info(f"Search检索到 {len(results)} 个相关文档片段")
            return results
        except Exception as e:
            logger.error(f"SearchAgent搜索失败: {e}")
            return []

    async def multi_query_search(self, sub_questions: List[SubQuestion], top_k_per_query: int = 4) -> List[Dict[str, Any]]:
        """对多个子问题并行检索"""
        tasks = [
            self.search(sq.question, top_k=top_k_per_query)
            for sq in sub_questions
        ]
        all_results = await asyncio.gather(*tasks, return_exceptions=True)

        merged = {}
        for sub_q, results in zip(sub_questions, all_results):
            if isinstance(results, Exception):
                continue
            for doc in results:
                content_hash = hash(doc["content"])
                if content_hash not in merged or doc["relevance_score"] > merged[content_hash]["relevance_score"]:
                    merged[content_hash] = {
                        **doc,
                        "sub_question_id": sub_q.id,
                    }

        final = list(merged.values())
        final.sort(key=lambda x: x["relevance_score"], reverse=True)
        logger.info(f"多查询合并后共 {len(final)} 个唯一文档片段")
        return final
