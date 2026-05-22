import asyncio
from contextlib import asynccontextmanager
from fastapi import FastAPI, UploadFile, File, Form, HTTPException
from fastapi.responses import StreamingResponse, JSONResponse
from fastapi.middleware.cors import CORSMiddleware
from sse_starlette.sse import EventSourceResponse
from typing import Optional
import json
import uuid
from loguru import logger

from config import Config
from core.io_layer import IOLayer
from rag.document_processor import DocumentProcessor
from rag.chains import RAGChains
from memory.memory_manager import MemoryManager
from agent.agent_layer import AgentLayer

config = Config()
io_layer = None
doc_processor = None
rag_chains = None
memory_manager = None
agent_layer = None

@asynccontextmanager
async def lifespan(app: FastAPI):
    global io_layer, doc_processor, rag_chains, memory_manager, agent_layer
    logger.info("初始化系统...")
    config.ensure_directories()
    io_layer = IOLayer(config)
    doc_processor = DocumentProcessor(config, io_layer)
    memory_manager = MemoryManager(config, io_layer)
    await memory_manager.init_redis()
    rag_chains = RAGChains(io_layer, doc_processor, memory_manager)
    agent_layer = AgentLayer(config, io_layer, rag_chains, doc_processor)
    logger.info("系统初始化完成")
    yield
    logger.info("关闭系统...")

app = FastAPI(title="企业知识库问答系统", version="1.0.0", lifespan=lifespan)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

@app.get("/")
async def root():
    return {"message": "企业知识库API", "status": "running"}


@app.post("/api/upload")
async def upload_document(file: UploadFile = File(...)):
    try:
        import os
        from pathlib import Path

        # 确保上传目录存在
        upload_dir = Path("data/uploads")
        upload_dir.mkdir(parents=True, exist_ok=True)

        # 保存文件
        file_path = upload_dir / file.filename
        content = await file.read()
        with open(file_path, "wb") as f:
            f.write(content)

        logger.info(f"文件已保存: {file_path}")

        # 处理文档：加载、分割、向量化
        documents = await doc_processor.load_document(file_path)
        logger.info(f"文档加载完成: {len(documents)} 页")

        chunks = await doc_processor.process_documents(documents)
        logger.info(f"文档处理完成: 生成 {len(chunks)} 个片段")

        return JSONResponse({
            "success": True,
            "filename": file.filename,
            "chunks": len(chunks),
            "message": f"文件上传成功，已处理为 {len(chunks)} 个知识片段"
        })
    except Exception as e:
        logger.error(f"上传失败: {e}")
        import traceback
        traceback.print_exc()
        return JSONResponse({
            "success": False,
            "message": str(e)
        }, status_code=500)
@app.post("/api/chat")
async def chat(question: str = Form(...), session_id: Optional[str] = Form(None), use_agent: bool = Form(False)):
    if not session_id:
        session_id = str(uuid.uuid4())
    try:
        if use_agent:
            result = await agent_layer.run(question)
            await memory_manager.add_interaction(session_id, question, result.get("answer", ""))
        else:
            result = await rag_chains.retrieval_qa_chain(question, session_id)
        return JSONResponse({
            "session_id": session_id,
            "answer": result.get("answer", ""),
            "confidence": result.get("confidence", 0.0),
            "sources": result.get("sources", []),
            "mode": "four_agent" if use_agent else "rag",
            "intermediate_steps": result.get("intermediate_steps", []),
            "sub_questions": result.get("sub_questions", []),
            "iterations": result.get("iterations", 0),
        })
    except Exception as e:
        logger.error(f"对话失败: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/api/chat/stream")
async def chat_stream(question: str = Form(...), session_id: Optional[str] = Form(None), use_agent: bool = Form(False)):
    if not session_id:
        session_id = str(uuid.uuid4())

    async def event_generator():
        try:
            if use_agent:
                full_answer = ""
                async for event in agent_layer.run_events(question):
                    event_type = event.get("type")
                    if event_type == "agent":
                        yield {"event": "agent", "data": json.dumps(event, ensure_ascii=False)}
                    elif event_type in ("pipeline_start", "iteration", "retry"):
                        yield {"event": "step", "data": json.dumps(event, ensure_ascii=False)}
                    elif event_type == "answer":
                        full_answer = event.get("content", "")
                        yield {
                            "event": "message",
                            "data": json.dumps({"content": full_answer, "done": False}, ensure_ascii=False),
                        }
                    elif event_type == "complete":
                        data = event.get("data", {})
                        yield {
                            "event": "message",
                            "data": json.dumps({
                                "done": True,
                                "session_id": session_id,
                                "mode": "four_agent",
                                "confidence": data.get("confidence", 0),
                                "sources": data.get("sources", []),
                                "intermediate_steps": data.get("intermediate_steps", []),
                                "sub_questions": data.get("sub_questions", []),
                            }, ensure_ascii=False),
                        }
                        await memory_manager.add_interaction(
                            session_id, question, data.get("answer", full_answer)
                        )
            else:
                retrieved_docs = await doc_processor.hybrid_search(question)
                context = "\n".join([doc.page_content for doc in retrieved_docs[:3]])
                full_answer = ""
                prompt = f"基于以下资料回答问题：\n\n资料：{context}\n\n问题：{question}"
                async for chunk in io_layer.stream_generate(prompt):
                    full_answer += chunk
                    yield {
                        "event": "message",
                        "data": json.dumps({"content": chunk, "done": False}, ensure_ascii=False),
                    }
                yield {
                    "event": "message",
                    "data": json.dumps({"done": True, "session_id": session_id, "mode": "rag"}, ensure_ascii=False),
                }
                await memory_manager.add_interaction(session_id, question, full_answer)
        except Exception as e:
            logger.error(f"流式对话失败: {e}")
            yield {"event": "error", "data": json.dumps({"error": str(e)}, ensure_ascii=False)}

    return EventSourceResponse(event_generator())

@app.get("/api/history/{session_id}")
async def get_history(session_id: str, limit: int = 10):
    history = await memory_manager.get_history(session_id, limit)
    return JSONResponse({"history": [{"content": str(h.content)} for h in history]})

@app.delete("/api/history/{session_id}")
async def clear_history(session_id: str):
    await memory_manager.clear_history(session_id)
    return JSONResponse({"success": True})

@app.get("/api/health")
async def health_check():
    return {"status": "healthy", "ollama": "connected" if io_layer else "unknown"}

if __name__ == "__main__":
    import uvicorn
    uvicorn.run("main:app", host="0.0.0.0", port=8000, reload=True)
