import json
import asyncio
from typing import AsyncIterator, Dict, Any, Optional, List
from dataclasses import dataclass
from tenacity import retry, stop_after_attempt, wait_exponential
from langchain_ollama import ChatOllama, OllamaEmbeddings
from langchain_core.messages import HumanMessage, AIMessage, SystemMessage
from langchain_core.output_parsers import PydanticOutputParser, JsonOutputParser
from pydantic import BaseModel, Field
from loguru import logger
import ollama


class StructuredAnswer(BaseModel):
    answer: str = Field(description="回答内容")
    confidence: float = Field(description="置信度 0-1", ge=0, le=1)
    sources: List[str] = Field(description="引用来源", default_factory=list)
    thinking: Optional[str] = Field(description="推理过程", default=None)

class IOLayer:
    def __init__(self, config):
        self.config = config
        self.llm = ChatOllama(
            model=config.LLM_MODEL,
            base_url=config.OLLAMA_BASE_URL,
            temperature=0.7,
            top_p=0.9,
            num_predict=2048,
            num_ctx=4096,
        )
        self.embeddings = OllamaEmbeddings(
            model=config.EMBEDDING_MODEL,
            base_url=config.OLLAMA_BASE_URL,
        )
        self.structured_parser = PydanticOutputParser(pydantic_object=StructuredAnswer)
        self.json_parser = JsonOutputParser()
        self.system_prompt = """你是一个专业的企业知识库助手。请基于提供的上下文回答问题。
要求：
1. 答案准确、简洁、专业
2. 如果不知道就说不知道，不要编造
3. 引用具体的文档来源
4. 用Markdown格式组织答案"""
        
    @retry(stop=stop_after_attempt(3), wait=wait_exponential(multiplier=1, min=2, max=10))
    async def generate(self, prompt: str, system_message: Optional[str] = None) -> str:
        try:
            messages = []
            if system_message:
                messages.append(SystemMessage(content=system_message))
            else:
                messages.append(SystemMessage(content=self.system_prompt))
            messages.append(HumanMessage(content=prompt))
            response = await self.llm.ainvoke(messages)
            return response.content
        except Exception as e:
            logger.error(f"LLM调用失败: {e}")
            raise
    
    async def stream_generate(self, prompt: str) -> AsyncIterator[str]:
        try:
            messages = [SystemMessage(content=self.system_prompt), HumanMessage(content=prompt)]
            async for chunk in self.llm.astream(messages):
                yield chunk.content
        except Exception as e:
            logger.error(f"流式生成失败: {e}")
            yield f"错误: {str(e)}"
    
    async def generate_structured(self, prompt: str, schema: BaseModel = None) -> Dict[str, Any]:
        parser = PydanticOutputParser(pydantic_object=schema or StructuredAnswer)
        format_instructions = parser.get_format_instructions()
        full_prompt = f"{prompt}\n\n请以JSON格式输出，格式如下：\n{format_instructions}"
        response = await self.generate(full_prompt)
        try:
            if "`json" in response:
                response = response.split("`json")[1].split("`")[0]
            elif "`" in response:
                response = response.split("`")[1].split("`")[0]
            parsed = json.loads(response)
            return parsed
        except Exception as e:
            logger.error(f"JSON解析失败: {e}")
            return {"answer": response, "confidence": 0.5, "sources": []}
    
    async def get_embedding(self, text: str) -> List[float]:
        try:
            embedding = await self.embeddings.aembed_query(text)
            return embedding
        except Exception as e:
            logger.error(f"Embedding失败: {e}")
            response = ollama.embeddings(model=self.config.EMBEDDING_MODEL, prompt=text)
            return response['embedding']
    
    async def batch_embedding(self, texts: List[str]) -> List[List[float]]:
        tasks = [self.get_embedding(text) for text in texts]
        return await asyncio.gather(*tasks)
