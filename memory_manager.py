import json
import asyncio
from typing import List, Dict, Any, Optional
from dataclasses import dataclass
from datetime import datetime
import redis.asyncio as redis
from langchain_core.messages import HumanMessage, AIMessage
from loguru import logger

@dataclass
class ConversationTurn:
    question: str
    answer: str
    timestamp: datetime
    confidence: float

class MemoryManager:
    def __init__(self, config, io_layer):
        self.config = config
        self.io_layer = io_layer
        self.redis_client = None
        self.memory_store: Dict[str, List[ConversationTurn]] = {}
    
    async def init_redis(self):
        self.redis_client = await redis.from_url(
            self.config.REDIS_URL,
            decode_responses=True,
            max_connections=20
        )
        logger.info("Redis连接成功")
    
    async def add_interaction(self, session_id: str, question: str, answer: str, confidence: float = 0.0):
        turn = ConversationTurn(question=question, answer=answer, timestamp=datetime.now(), confidence=confidence)
        if session_id not in self.memory_store:
            self.memory_store[session_id] = []
        self.memory_store[session_id].append(turn)
        if len(self.memory_store[session_id]) > 50:
            self.memory_store[session_id] = self.memory_store[session_id][-50:]
        if self.redis_client:
            await self._save_to_redis(session_id, turn)
    
    async def get_history(self, session_id: str, limit: int = 10) -> List:
        messages = []
        turns = self.memory_store.get(session_id, [])[-limit:]
        if not turns and self.redis_client:
            turns = await self._load_from_redis(session_id, limit)
        for turn in turns:
            messages.append(HumanMessage(content=turn.question))
            messages.append(AIMessage(content=turn.answer))
        return messages
    
    async def clear_history(self, session_id: str):
        if session_id in self.memory_store:
            del self.memory_store[session_id]
        if self.redis_client:
            await self.redis_client.delete(f"history:{session_id}")
        logger.info(f"已清空会话历史: {session_id}")
    
    async def _save_to_redis(self, session_id: str, turn: ConversationTurn):
        key = f"history:{session_id}"
        data = {"question": turn.question, "answer": turn.answer, "timestamp": turn.timestamp.isoformat(), "confidence": turn.confidence}
        await self.redis_client.lpush(key, json.dumps(data))
        await self.redis_client.ltrim(key, 0, 99)
        await self.redis_client.expire(key, self.config.REDIS_TTL)
    
    async def _load_from_redis(self, session_id: str, limit: int) -> List[ConversationTurn]:
        key = f"history:{session_id}"
        items = await self.redis_client.lrange(key, 0, limit - 1)
        turns = []
        for item in items:
            data = json.loads(item)
            turn = ConversationTurn(question=data["question"], answer=data["answer"], timestamp=datetime.fromisoformat(data["timestamp"]), confidence=data.get("confidence", 0.0))
            turns.append(turn)
        return list(reversed(turns))
