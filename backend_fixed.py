from fastapi import FastAPI, UploadFile, File, Form
from fastapi.responses import JSONResponse, StreamingResponse
from fastapi.middleware.cors import CORSMiddleware
import uvicorn
import os
import json
import asyncio
from pathlib import Path

app = FastAPI()

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# 创建目录
os.makedirs("data/uploads", exist_ok=True)
os.makedirs("data/vectors", exist_ok=True)

# 尝试导入 RAG 模块
try:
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
    
    @app.on_event("startup")
    async def startup():
        global io_layer, doc_processor, rag_chains, memory_manager, agent_layer
        io_layer = IOLayer(config)
        doc_processor = DocumentProcessor(config, io_layer)
        memory_manager = MemoryManager(config, io_layer)
        await memory_manager.init_redis()
        rag_chains = RAGChains(io_layer, doc_processor, memory_manager)
        agent_layer = AgentLayer(config, io_layer, rag_chains, doc_processor)
        print("系统初始化完成")
    
    USE_FULL_SYSTEM = True
except Exception as e:
    print(f"完整系统加载失败: {e}")
    USE_FULL_SYSTEM = False


@app.get("/")
async def root():
    return {"message": "企业知识库API", "status": "running"}

@app.get("/api/health")
async def health():
    return {"status": "healthy"}

@app.post("/api/upload")
async def upload_document(file: UploadFile = File(...)):
    if not USE_FULL_SYSTEM:
        # 简单保存
        file_path = f"data/uploads/{file.filename}"
        content = await file.read()
        with open(file_path, "wb") as f:
            f.write(content)
        return {"success": True, "filename": file.filename, "chunks": 1, "message": "文件已保存（简化模式）"}
    
    try:
        file_path = config.UPLOAD_DIR / file.filename
        content = await file.read()
        with open(file_path, "wb") as f:
            f.write(content)
        
        # 处理文档
        documents = await doc_processor.load_document(file_path)
        chunks = await doc_processor.process_documents(documents)
        
        return JSONResponse({
            "success": True,
            "filename": file.filename,
            "chunks": len(chunks),
            "message": f"文件上传成功，已处理为 {len(chunks)} 个片段"
        })
    except Exception as e:
        return JSONResponse({"success": False, "message": str(e)}, status_code=500)

@app.post("/api/chat/stream")
async def chat_stream(question: str = Form(...), session_id: str = Form(None), use_agent: bool = Form(False)):
    if not USE_FULL_SYSTEM:
        # 模拟回答
        async def fake_stream():
            answer = f"【简化模式】收到问题：{question}\n\n请安装完整依赖（langchain, ollama等）以获得真正的AI回答。"
            for char in answer:
                yield f"data: {json.dumps({'content': char, 'done': False})}\n\n"
                await asyncio.sleep(0.03)
            yield f"data: {json.dumps({'done': True, 'session_id': session_id or 'test'})}\n\n"
        return StreamingResponse(fake_stream(), media_type="text/event-stream")
    
    async def generate():
        try:
            # 使用 RAG 链
            result = await rag_chains.retrieval_qa_chain(question, session_id or "default")
            answer = result.get("answer", "无法生成回答")
            for char in answer:
                yield f"data: {json.dumps({'content': char, 'done': False})}\n\n"
                await asyncio.sleep(0.01)
            yield f"data: {json.dumps({'done': True, 'session_id': session_id or 'test'})}\n\n"
        except Exception as e:
            yield f"data: {json.dumps({'content': f'错误: {str(e)}', 'done': True})}\n\n"
    
    return StreamingResponse(generate(), media_type="text/event-stream")

@app.post("/api/chat")
async def chat(question: str = Form(...), session_id: str = Form(None), use_agent: bool = Form(False)):
    if not USE_FULL_SYSTEM:
        return {"answer": f"简化模式：{question}"}
    
    result = await rag_chains.retrieval_qa_chain(question, session_id or "default")
    return JSONResponse(result)

if __name__ == "__main__":
    uvicorn.run(app, host="127.0.0.1", port=8000)