#!/usr/bin/env python3
"""
语音备忘录 - FastAPI 后端
提供静态文件服务 + Whisper 语音转写
"""
import os
import tempfile
import asyncio
from pathlib import Path

from fastapi import FastAPI, File, UploadFile, HTTPException
from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse, JSONResponse
import whisper

# ========== 配置 ==========
STATIC_DIR = Path(__file__).parent / "static"
MODEL_SIZE = "tiny"  # tiny/base/small/medium/large，tiny 最快，适合实时场景

# ========== 加载 Whisper 模型（应用启动时加载，避免每次请求都加载）==========
print(f"[Whisper] 正在加载 {MODEL_SIZE} 模型，首次需要下载，请稍候...")
whisper_model = whisper.load_model(MODEL_SIZE)
print(f"[Whisper] {MODEL_SIZE} 模型加载完成！")

# ========== FastAPI 应用 ==========
app = FastAPI(title="语音备忘录", version="1.0.0")

# 挂载静态文件
app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")


@app.get("/")
async def root():
    """返回首页"""
    return FileResponse(str(STATIC_DIR / "index.html"))


@app.post("/api/transcribe")
async def transcribe_audio(audio: UploadFile = File(...)):
    """
    接收音频文件，使用 Whisper 进行语音转文字
    支持格式：webm, mp3, wav, m4a, mp4 等
    """
    if not audio.content_type or not (
        audio.content_type.startswith("audio/") or
        audio.content_type == "video/webm" or
        audio.content_type == "video/mp4" or
        audio.content_type == "application/octet-stream"
    ):
        raise HTTPException(status_code=400, detail=f"不支持的文件类型: {audio.content_type}，请上传音频文件")

    # 保存上传的音频到临时文件
    suffix = Path(audio.filename or "audio.webm").suffix or ".webm"
    with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
        content = await audio.read()
        tmp.write(content)
        tmp_path = tmp.name

    try:
        # Whisper 转写
        # 在子线程中运行，避免阻塞事件循环
        loop = asyncio.get_event_loop()
        result = await loop.run_in_executor(
            None,
            lambda: whisper_model.transcribe(tmp_path, language="zh", fp16=False)
        )
        text = result.get("text", "").strip()
        return JSONResponse({"text": text, "success": True})
    except Exception as e:
        print(f"[Whisper Error] {e}")
        raise HTTPException(status_code=500, detail=f"转写失败: {str(e)}")
    finally:
        # 清理临时文件
        try:
            os.unlink(tmp_path)
        except Exception:
            pass


@app.get("/api/health")
async def health():
    """健康检查"""
    return {"status": "ok", "model": MODEL_SIZE}


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8080)
