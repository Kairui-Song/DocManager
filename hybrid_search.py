from fastapi import FastAPI, UploadFile, File
from fastapi.responses import JSONResponse
from fastapi.middleware.cors import CORSMiddleware
import uvicorn
import os

app = FastAPI()

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# 创建上传目录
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
async def chat(question: str = None):
    return {"answer": f"收到问题: {question}，请确保已上传文档并安装 Ollama"}

if __name__ == "__main__":
    uvicorn.run(app, host="127.0.0.1", port=8000)