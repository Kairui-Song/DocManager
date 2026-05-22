import asyncio
import sys
import os

sys.path.insert(0, os.path.dirname(__file__))

from config import Config
from core.io_layer import IOLayer
from rag.document_processor import DocumentProcessor
from rag.chains import RAGChains
from memory.memory_manager import MemoryManager


async def test():
    config = Config()
    io_layer = IOLayer(config)
    doc_processor = DocumentProcessor(config, io_layer)
    memory_manager = MemoryManager(config, io_layer)
    await memory_manager.init_redis()

    chains = RAGChains(io_layer, doc_processor, memory_manager)

    # 测试问题
    questions = [
        "这篇论文的主要研究内容是什么？",
        "提出的算法有什么创新点？",
        "算法的核心步骤有哪些？",
    ]

    for q in questions:
        print(f"\n{'=' * 50}")
        print(f"问题: {q}")
        result = await chains.retrieval_qa_chain(q, "test_session")
        print(f"回答: {result['answer'][:300]}...")
        print(f"置信度: {result['confidence']}")
        print(f"来源: {result['sources']}")


if __name__ == "__main__":
    asyncio.run(test())