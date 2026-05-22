from fastapi import FastAPI, UploadFile, File, Form
from fastapi.responses import JSONResponse, StreamingResponse
from fastapi.middleware.cors import CORSMiddleware
import uvicorn
import os
import json
import asyncio

app = FastAPI()

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

os.makedirs("data/uploads", exist_ok=True)

# 尝试使用 Ollama
try:
    from langchain_ollama import ChatOllama
    llm = ChatOllama(model="qwen2.5:7b", base_url="http://localhost:11434")
    OLLAMA_AVAILABLE = True
    print("✅ Ollama 已连接")
except Exception as e:
    OLLAMA_AVAILABLE = False
    print(f"❌ Ollama 不可用: {e}")

@app.get("/")
async def root():
    return {"message": "企业知识库API", "status": "running"}

@app.get("/api/health")
async def health():
    return {"status": "healthy"}

@app.post("/api/upload")
async def upload_file(file: UploadFile = File(...)):
    file_path = f"data/uploads/{file.filename}"
    content = await file.read()
    with open(file_path, "wb") as f:
        f.write(content)
    return {"success": True, "filename": file.filename, "message": "上传成功"}

@app.post("/api/chat/stream")
async def chat_stream(question: str = Form(...), session_id: str = Form(None), use_agent: bool = Form(False)):
    async def generate():
        if not OLLAMA_AVAILABLE:
            msg = "❌ Ollama 未安装或未运行。请执行：\n1. 下载 Ollama: https://ollama.com/download/windows\n2. 运行: ollama serve\n3. 下载模型: ollama pull qwen2.5:7b"
            for char in msg:
                yield f"data: {json.dumps({'content': char, 'done': False})}\n\n"
                await asyncio.sleep(0.02)
            yield f"data: {json.dumps({'done': True})}\n\n"
            return
        
        try:
            # 读取已上传的文档内容
            docs_content = ""
            uploads_dir = "data/uploads"
            for filename in os.listdir(uploads_dir):
                if filename.endswith('.pdf') or filename.endswith('.txt'):
                    docs_content += f"\n文件: {filename}\n"
            
            prompt = f"""基于以下文档回答问题。

文档内容：
{docs_content}

用户问题：{question}

请根据文档内容回答："""
            
            response = llm.invoke(prompt)
            answer = response.content
            
            for char in answer:
                yield f"data: {json.dumps({'content': char, 'done': False})}\n\n"
                await asyncio.sleep(0.01)
            yield f"data: {json.dumps({'done': True, 'session_id': session_id or 'test'})}\n\n"
        except Exception as e:
            yield f"data: {json.dumps({'content': f'错误: {str(e)}', 'done': True})}\n\n"
    
    return StreamingResponse(generate(), media_type="text/event-stream")

if __name__ == "__main__":
    uvicorn.run(app, host="127.0.0.1", port=8000)