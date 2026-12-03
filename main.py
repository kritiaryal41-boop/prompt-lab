import json
import os
import time
from pathlib import Path
from typing import Iterator

from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse, StreamingResponse
from google import genai
from google.genai import types
from google.genai.errors import APIError
from pydantic import BaseModel, Field


ROOT = Path(__file__).resolve().parent
load_dotenv(ROOT / ".env")

app = FastAPI(title="Prompt Lab")
MODEL_NAME = os.getenv("GEMINI_MODEL", "gemini-2.5-flash")


class GenerateRequest(BaseModel):
    system_instruction: str = Field(default="", max_length=8000)
    prompt: str = Field(min_length=1, max_length=20000)
    temperature: float = Field(default=0.7, ge=0.0, le=1.0, allow_inf_nan=False)
    max_tokens: int = Field(default=512, ge=1, le=8192)


def _event(name: str, data: dict) -> str:
    return f"event: {name}\ndata: {json.dumps(data, ensure_ascii=False)}\n\n"


@app.get("/")
def home():
    return FileResponse(ROOT / "static" / "index.html")


@app.get("/api/status")
def status():
    return {"api_key_configured": bool(os.getenv("GEMINI_API_KEY")), "model": MODEL_NAME}


@app.post("/api/generate")
def generate(request: GenerateRequest):
    prompt = request.prompt.strip()
    if not prompt:
        raise HTTPException(status_code=400, detail="Enter a user prompt.")

    api_key = os.getenv("GEMINI_API_KEY")
    if not api_key:
        raise HTTPException(
            status_code=503,
            detail="GEMINI_API_KEY is not set. Add it to the project .env file.",
        )

    client = genai.Client(api_key=api_key)
    config = types.GenerateContentConfig(
        system_instruction=request.system_instruction.strip() or None,
        temperature=request.temperature,
        max_output_tokens=request.max_tokens,
    )

    def stream() -> Iterator[str]:
        started = time.perf_counter()
        answer_parts = []
        input_tokens = None
        output_tokens = None
        try:
            try:
                for chunk in client.models.generate_content_stream(
                    model=MODEL_NAME,
                    contents=prompt,
                    config=config,
                ):
                    text = chunk.text or ""
                    if text:
                        answer_parts.append(text)
                        yield _event("chunk", {"text": text})

                    usage = chunk.usage_metadata
                    if usage is not None:
                        input_tokens = usage.prompt_token_count
                        output_tokens = usage.candidates_token_count

                if not answer_parts:
                    yield _event("error", {"detail": "Gemini returned an empty response."})
                    return

                yield _event(
                    "metadata",
                    {
                        "model": MODEL_NAME,
                        "input_tokens": input_tokens,
                        "output_tokens": output_tokens,
                        "latency_ms": round((time.perf_counter() - started) * 1000),
                        "temperature": request.temperature,
                        "max_tokens": request.max_tokens,
                    },
                )
            except APIError as exc:
                yield _event(
                    "error",
                    {
                        "detail": (
                            f"Gemini request failed (HTTP {exc.code}). "
                            "Check the API key, model, and request settings."
                        )
                    },
                )
        finally:
            client.close()

    return StreamingResponse(
        stream(),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )
