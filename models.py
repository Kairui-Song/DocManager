"""四个Agent协作系统 - 数据模型层"""
from typing import List, Dict, Any, Optional
from pydantic import BaseModel, Field


class SubQuestion(BaseModel):
    """分解后的子问题"""
    id: int = 0
    question: str = ""
    topic: str = ""
    priority: int = 1


class DocumentChunk(BaseModel):
    """检索到的文档片段"""
    content: str = ""
    source: str = ""
    relevance_score: float = 0.0
    sub_question_id: int = 0


class DraftAnswer(BaseModel):
    """草稿答案"""
    answer: str = ""
    covered_sub_questions: List[int] = []
    missing_info: List[str] = []


class ReviewResult(BaseModel):
    """审查结果"""
    is_qualified: bool = False
    quality_score: float = 0.0
    issues: List[str] = Field(default_factory=list)
    improvements: List[str] = Field(default_factory=list)


class AgentPipelineState(BaseModel):
    """流水线状态"""
    original_question: str = ""
    sub_questions: List[SubQuestion] = []
    retrieved_docs: List[Dict[str, Any]] = []
    draft_answer: str = ""
    review_result: Optional[ReviewResult] = None
    iterations: int = 0
    max_iterations: int = 3
    need_loopback: bool = False
    intermediate_steps: List[str] = []
