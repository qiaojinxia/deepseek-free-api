"""
DeepSeek Web Chat -> OpenAI API Proxy

A local service that accepts OpenAI-compatible API requests and forwards them
to DeepSeek's web chat API, converting the response format accordingly.

Usage:
    python main.py
    # or
    uvicorn main:app --host 0.0.0.0 --port 8787

Then point your OpenAI client to http://localhost:8787/v1
"""

import json
import logging
import time
import uuid
from contextlib import asynccontextmanager
from typing import Optional, Union

import uvicorn
from fastapi import FastAPI, HTTPException, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse, StreamingResponse
from pydantic import BaseModel, Field

from config import CONFIG
from deepseek_client import DeepSeekClient

# ---------------------------------------------------------------------------
# Logging
# ---------------------------------------------------------------------------

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
logger = logging.getLogger("dsv4")

# ---------------------------------------------------------------------------
# App lifecycle
# ---------------------------------------------------------------------------

client: Optional[DeepSeekClient] = None


@asynccontextmanager
async def lifespan(app: FastAPI):
    global client
    client = DeepSeekClient()
    logger.info("DeepSeek proxy started on port %s", CONFIG["server"]["port"])
    logger.info("OpenAI base URL: http://localhost:%s/v1", CONFIG["server"]["port"])
    yield
    if client:
        await client.close()
    logger.info("DeepSeek proxy stopped")


app = FastAPI(
    title="DeepSeek -> OpenAI API Proxy",
    version="1.0.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# ---------------------------------------------------------------------------
# Auth middleware
# ---------------------------------------------------------------------------

@app.middleware("http")
async def check_api_key(request: Request, call_next):
    """Optional API key authentication for the proxy itself."""
    # Skip auth for health check and docs
    if request.url.path in ("/", "/health", "/docs", "/openapi.json", "/redoc"):
        return await call_next(request)

    expected_key = CONFIG["server"].get("api_key")
    if expected_key:
        auth_header = request.headers.get("authorization", "")
        if auth_header.startswith("Bearer "):
            provided_key = auth_header[7:]
        else:
            provided_key = auth_header

        if provided_key != expected_key:
            return JSONResponse(
                status_code=401,
                content={"error": {"message": "Invalid API key", "type": "auth_error"}},
            )

    return await call_next(request)


# ---------------------------------------------------------------------------
# Pydantic models (OpenAI-compatible)
# ---------------------------------------------------------------------------

class ChatMessage(BaseModel):
    role: str
    content: str
    name: Optional[str] = None


class ChatCompletionRequest(BaseModel):
    model: str = "deepseek-chat"
    messages: list[ChatMessage]
    temperature: Optional[float] = None
    top_p: Optional[float] = None
    max_tokens: Optional[int] = None
    stream: bool = False
    n: int = 1
    stop: Optional[Union[list, str]] = None
    presence_penalty: Optional[float] = None
    frequency_penalty: Optional[float] = None
    user: Optional[str] = None


# ---------------------------------------------------------------------------
# Helper functions
# ---------------------------------------------------------------------------

def _gen_completion_id() -> str:
    return f"chatcmpl-{uuid.uuid4().hex[:24]}"


def _messages_to_prompt(messages: list[ChatMessage]) -> str:
    """
    Convert OpenAI messages array to a single prompt for DeepSeek web chat.

    DeepSeek's web chat API takes a single prompt string, so we need to
    combine the conversation history into one prompt. The system message
    is prepended as context.
    """
    parts = []
    system_parts = []

    for msg in messages:
        if msg.role == "system":
            system_parts.append(msg.content)
        elif msg.role == "user":
            parts.append(f"User: {msg.content}")
        elif msg.role == "assistant":
            parts.append(f"Assistant: {msg.content}")

    prompt = ""
    if system_parts:
        prompt = "[System Instructions]\n" + "\n".join(system_parts) + "\n\n"

    # If only one user message and no history, send it directly
    if len(messages) == 1 and messages[0].role == "user":
        return messages[0].content

    # If last message is user with system prompt
    if len(messages) == 2 and messages[0].role == "system" and messages[1].role == "user":
        return prompt + messages[1].content

    # Multi-turn: include conversation history
    if parts:
        prompt += "\n".join(parts)

    return prompt


def _build_chunk(
    completion_id: str,
    model: str,
    content: str = "",
    role: Optional[str] = None,
    finish_reason: Optional[str] = None,
    reasoning_content: Optional[str] = None,
) -> dict:
    """Build an OpenAI-compatible streaming chunk."""
    delta = {}
    if role:
        delta["role"] = role
    if content:
        delta["content"] = content
    if reasoning_content:
        delta["reasoning_content"] = reasoning_content

    chunk = {
        "id": completion_id,
        "object": "chat.completion.chunk",
        "created": int(time.time()),
        "model": model,
        "choices": [
            {
                "index": 0,
                "delta": delta,
                "finish_reason": finish_reason,
            }
        ],
    }
    return chunk


def _build_response(
    completion_id: str,
    model: str,
    content: str,
    reasoning_content: Optional[str] = None,
) -> dict:
    """Build an OpenAI-compatible non-streaming response."""
    message = {
        "role": "assistant",
        "content": content,
    }
    if reasoning_content:
        message["reasoning_content"] = reasoning_content

    return {
        "id": completion_id,
        "object": "chat.completion",
        "created": int(time.time()),
        "model": model,
        "choices": [
            {
                "index": 0,
                "message": message,
                "finish_reason": "stop",
            }
        ],
        "usage": {
            "prompt_tokens": 0,
            "completion_tokens": 0,
            "total_tokens": 0,
        },
    }


# ---------------------------------------------------------------------------
# API Endpoints
# ---------------------------------------------------------------------------

@app.get("/")
async def root():
    return {"message": "DeepSeek -> OpenAI API Proxy", "status": "running"}


@app.get("/health")
async def health():
    return {"status": "ok"}


@app.get("/v1/models")
async def list_models():
    """List available models (OpenAI-compatible). Any model name is accepted."""
    # Expose common model names so clients see them in the list
    model_names = [
        "deepseek-chat",
        "deepseek-reasoner",
        "deepseek-search",
        "gpt-4o",
        "gpt-4o-mini",
        "gpt-4",
        "gpt-4-turbo",
        "gpt-3.5-turbo",
        "claude-3.5-sonnet",
    ]
    return {
        "object": "list",
        "data": [
            {
                "id": name,
                "object": "model",
                "created": 1700000000,
                "owned_by": "deepseek-proxy",
            }
            for name in model_names
        ],
    }


@app.post("/v1/chat/completions")
async def chat_completions(request: ChatCompletionRequest):
    """
    OpenAI-compatible chat completions endpoint.

    Converts the request to DeepSeek web chat format, sends it,
    and converts the response back to OpenAI format.
    """
    global client
    if client is None:
        raise HTTPException(status_code=503, detail="Service not initialized")

    # Map any model name to DeepSeek options (accept any model string)
    # Keywords "reasoner"/"think"/"r1" → thinking mode
    # Keywords "search" → search mode
    # Everything else → standard chat
    model_lower = request.model.lower()
    model_config = CONFIG["deepseek"].get("models", {}).get(request.model, {})
    if model_config:
        thinking_enabled = model_config.get("thinking_enabled", False)
        search_enabled = model_config.get("search_enabled", False)
    elif any(kw in model_lower for kw in ("reasoner", "think", "r1")):
        thinking_enabled = True
        search_enabled = False
    elif "search" in model_lower:
        thinking_enabled = False
        search_enabled = True
    else:
        thinking_enabled = False
        search_enabled = False

    # Convert messages to a single prompt
    prompt = _messages_to_prompt(request.messages)
    completion_id = _gen_completion_id()

    logger.info(
        "Chat completion request: model=%s stream=%s thinking=%s search=%s prompt_len=%d",
        request.model, request.stream, thinking_enabled, search_enabled, len(prompt),
    )

    if request.stream:
        return StreamingResponse(
            _stream_response(completion_id, request.model, prompt, thinking_enabled, search_enabled),
            media_type="text/event-stream",
            headers={
                "Cache-Control": "no-cache",
                "Connection": "keep-alive",
                "X-Accel-Buffering": "no",
            },
        )
    else:
        return await _non_stream_response(completion_id, request.model, prompt, thinking_enabled, search_enabled)


async def _stream_response(
    completion_id: str,
    model: str,
    prompt: str,
    thinking_enabled: bool,
    search_enabled: bool,
):
    """Generate SSE stream in OpenAI format."""

    # Send initial role chunk
    chunk = _build_chunk(completion_id, model, role="assistant")
    yield f"data: {json.dumps(chunk, ensure_ascii=False)}\n\n"

    has_error = False

    async for event in client.stream_chat(
        prompt=prompt,
        thinking_enabled=thinking_enabled,
        search_enabled=search_enabled,
    ):
        event_type = event.get("type", "")
        content = event.get("content", "")

        if event_type == "text" and content:
            chunk = _build_chunk(completion_id, model, content=content)
            yield f"data: {json.dumps(chunk, ensure_ascii=False)}\n\n"

        elif event_type == "thinking" and content:
            chunk = _build_chunk(completion_id, model, reasoning_content=content)
            yield f"data: {json.dumps(chunk, ensure_ascii=False)}\n\n"

        elif event_type == "error":
            # Send error as content so the client can see it
            chunk = _build_chunk(completion_id, model, content=f"\n[Error: {content}]")
            yield f"data: {json.dumps(chunk, ensure_ascii=False)}\n\n"
            has_error = True

        elif event_type == "done":
            break

    # Send finish chunk
    finish_chunk = _build_chunk(completion_id, model, finish_reason="stop")
    yield f"data: {json.dumps(finish_chunk, ensure_ascii=False)}\n\n"
    yield "data: [DONE]\n\n"


async def _non_stream_response(
    completion_id: str,
    model: str,
    prompt: str,
    thinking_enabled: bool,
    search_enabled: bool,
) -> JSONResponse:
    """Collect full response and return as OpenAI JSON."""
    full_content = []
    full_thinking = []

    async for event in client.stream_chat(
        prompt=prompt,
        thinking_enabled=thinking_enabled,
        search_enabled=search_enabled,
    ):
        event_type = event.get("type", "")
        content = event.get("content", "")

        if event_type == "text" and content:
            full_content.append(content)
        elif event_type == "thinking" and content:
            full_thinking.append(content)
        elif event_type == "error":
            raise HTTPException(status_code=502, detail=content)
        elif event_type == "done":
            break

    response = _build_response(
        completion_id,
        model,
        "".join(full_content),
        reasoning_content="".join(full_thinking) if full_thinking else None,
    )
    return JSONResponse(content=response)


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    uvicorn.run(
        "main:app",
        host=CONFIG["server"]["host"],
        port=CONFIG["server"]["port"],
        log_level="info",
    )
