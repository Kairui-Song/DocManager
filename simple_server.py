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

os.makedirs("uploads", exist_ok=True)

@app.get("/")
async def root():
    return {"message": "API is running", "status": "ok"}

@app.get("/api/health")
async def health():
    return {"status": "healthy"}

@app.post("/api/upload")
async def upload_file(file: UploadFile = File(...)):
    try:
        content = await file.read()
        file_path = f"uploads/{file.filename}"
        with open(file_path, "wb") as f:
            f.write(content)
        return {"success": True, "filename": file.filename, "message": "上传成功"}
    except Exception as e:
        return JSONResponse({"success": False, "message": str(e)}, status_code=500)

@app.post("/api/chat")
async def chat(question: str = Form(...), session_id: str = Form(None), use_agent: bool = Form(False)):
    return JSONResponse({
        "session_id": session_id or "test",
        "answer": f"收到问题：{question}\n\n这是测试回复。请安装 Ollama 并下载模型后使用完整版。",
        "confidence": 0.8,
        "sources": []
    })

@app.post("/api/chat/stream")
async def chat_stream(question: str = Form(...), session_id: str = Form(None), use_agent: bool = Form(False)):
    async def generate():
        # 模拟流式输出
        response_text = f"收到问题：{question}\n\n这是流式回复。请安装 Ollama 后获得更好的回答。"
        for char in response_text:
            yield f"data: {json.dumps({'content': char, 'done': False})}\n\n"
            await asyncio.sleep(0.05)
        yield f"data: {json.dumps({'done': True, 'session_id': session_id or 'test'})}\n\n"
    
    return StreamingResponse(generate(), media_type="text/event-stream")

if __name__ == "__main__":
    uvicorn.run(app, host="127.0.0.1", port=8000)