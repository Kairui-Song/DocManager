"""Agent Layer — 四Agent协作入口"""
from typing import Dict, Any, AsyncIterator
from loguru import logger
from agent.orchestrator import Orchestrator


class AgentLayer:
    def __init__(self, config, io_layer, rag_chains, document_processor):
        self.config = config
        self.io_layer = io_layer
        self.rag_chains = rag_chains
        self.document_processor = document_processor
        self.orchestrator = Orchestrator(io_layer, document_processor)

    async def run(self, input_text: str) -> Dict[str, Any]:
        """使用四个Agent协作处理问题"""
        logger.info(f"四Agent模式启动: {input_text}")
        return await self.orchestrator.run(input_text)

    async def run_events(self, input_text: str) -> AsyncIterator[Dict[str, Any]]:
        """流式输出四Agent协作事件"""
        logger.info(f"四Agent流式模式启动: {input_text}")
        async for event in self.orchestrator.run_events(input_text):
            yield event
