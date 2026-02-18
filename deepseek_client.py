"""
DeepSeek Web Chat API Client

Handles:
- Proof-of-Work (POW) challenge via Node.js WASM solver
- Chat session creation / reuse
- Streaming chat completion requests
- SSE response parsing
"""

import asyncio
import base64
import json
import logging
import os
import time
import uuid
from typing import AsyncIterator, Optional, Dict, Any

import httpx

from config import CONFIG

logger = logging.getLogger(__name__)

POW_WORKER_PATH = os.path.join(os.path.dirname(__file__), "pow_worker.js")


# ---------------------------------------------------------------------------
# POW Solver (calls Node.js + WASM)
# ---------------------------------------------------------------------------

async def solve_pow_challenge(challenge_config: Dict[str, Any]) -> Optional[str]:
    """
    Solve a DeepSeek POW challenge by invoking the Node.js WASM solver.
    Returns the base64-encoded x-ds-pow-response header value.
    """
    input_data = json.dumps({
        "challenge": challenge_config["challenge"],
        "salt": challenge_config["salt"],
        "difficulty": challenge_config["difficulty"],
        "expire_at": challenge_config["expire_at"],
    })

    logger.info(
        "Solving POW (difficulty=%s) via Node.js ...",
        challenge_config.get("difficulty"),
    )
    t0 = time.time()

    try:
        proc = await asyncio.create_subprocess_exec(
            "node", POW_WORKER_PATH,
            stdin=asyncio.subprocess.PIPE,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
        )
        stdout, stderr = await asyncio.wait_for(
            proc.communicate(input_data.encode()),
            timeout=30,
        )

        if proc.returncode != 0:
            logger.error("POW worker failed (rc=%d): %s", proc.returncode, stderr.decode())
            return None

        result = json.loads(stdout.decode().strip())
        if "error" in result:
            logger.error("POW worker error: %s", result["error"])
            return None

        answer = result["answer"]
        elapsed = time.time() - t0
        logger.info("POW solved: answer=%d  (%.2fs)", answer, elapsed)

        pow_response = {
            "algorithm": challenge_config["algorithm"],
            "challenge": challenge_config["challenge"],
            "salt": challenge_config["salt"],
            "answer": answer,
            "signature": challenge_config["signature"],
            "target_path": challenge_config["target_path"],
        }
        return base64.b64encode(json.dumps(pow_response).encode()).decode()

    except asyncio.TimeoutError:
        logger.error("POW solver timed out after 30s")
        return None
    except Exception as e:
        logger.error("POW solver error: %s", e, exc_info=True)
        return None


# ---------------------------------------------------------------------------
# DeepSeek Client
# ---------------------------------------------------------------------------

class DeepSeekClient:
    """Client for the DeepSeek web chat API."""

    def __init__(self):
        cfg = CONFIG["deepseek"]
        self.base_url: str = cfg["base_url"].rstrip("/")
        self.bearer_token: str = cfg["bearer_token"]
        self.cookies: dict = cfg.get("cookies", {})
        self.user_agent: str = cfg.get(
            "user_agent",
            "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36 "
            "(KHTML, like Gecko) Chrome/131.0.0.0 Safari/537.36",
        )
        self.models: dict = cfg.get("models", {})

        # Static session_id from config (reuse existing session)
        self.static_session_id: Optional[str] = cfg.get("session_id")

        # Track current fragment type (text vs thinking) during streaming
        self._current_type: str = "text"

        # Persistent async HTTP client (created lazily)
        self._http: Optional[httpx.AsyncClient] = None

    # ------------------------------------------------------------------
    # HTTP helpers
    # ------------------------------------------------------------------

    async def _get_http(self) -> httpx.AsyncClient:
        if self._http is None or self._http.is_closed:
            self._http = httpx.AsyncClient(
                base_url=self.base_url,
                timeout=httpx.Timeout(connect=15, read=120, write=15, pool=15),
                follow_redirects=True,
            )
        return self._http

    def _common_headers(self) -> dict:
        """Headers shared across all requests to DeepSeek."""
        return {
            "accept": "*/*",
            "accept-language": "en-US,en;q=0.9,zh-CN;q=0.8,zh;q=0.7",
            "authorization": f"Bearer {self.bearer_token}",
            "content-type": "application/json",
            "origin": self.base_url,
            "user-agent": self.user_agent,
            "x-app-version": "20241129.1",
            "x-client-locale": "en_US",
            "x-client-platform": "web",
            "x-client-timezone-offset": "28800",
            "x-client-version": "1.7.0",
        }

    def _cookie_header(self) -> str:
        """Build a cookie string from config."""
        return "; ".join(f"{k}={v}" for k, v in self.cookies.items())

    # ------------------------------------------------------------------
    # POW challenge
    # ------------------------------------------------------------------

    async def _fetch_and_solve_pow(
        self, target_path: str = "/api/v0/chat/completion"
    ) -> Optional[str]:
        """
        Fetch a POW challenge from DeepSeek, solve it via Node.js WASM,
        and return the base64-encoded x-ds-pow-response header value.
        """
        http = await self._get_http()
        headers = self._common_headers()
        headers["cookie"] = self._cookie_header()

        try:
            resp = await http.post(
                "/api/v0/chat/create_pow_challenge",
                headers=headers,
                json={"target_path": target_path},
            )
            resp.raise_for_status()
            data = resp.json()
            logger.debug(
                "POW challenge raw: %s",
                json.dumps(data, ensure_ascii=False)[:1000],
            )

            # Extract: data -> biz_data -> challenge -> {algorithm, challenge, salt, ...}
            challenge_config = data["data"]["biz_data"]["challenge"]
            logger.info(
                "POW challenge: algo=%s difficulty=%s expire_at=%s",
                challenge_config.get("algorithm"),
                challenge_config.get("difficulty"),
                challenge_config.get("expire_at"),
            )

            return await solve_pow_challenge(challenge_config)

        except KeyError as e:
            logger.error("Unexpected POW response structure: missing key %s in %s", e, data)
            return None
        except Exception as e:
            logger.error("Failed to fetch/solve POW: %s", e, exc_info=True)
            return None

    # ------------------------------------------------------------------
    # Session management
    # ------------------------------------------------------------------

    async def create_session(self) -> Optional[str]:
        """
        Get or create a chat session ID.
        If a static session_id is configured, return that.
        """
        if self.static_session_id:
            logger.info("Using configured session_id: %s", self.static_session_id)
            return self.static_session_id

        http = await self._get_http()
        headers = self._common_headers()
        headers["cookie"] = self._cookie_header()

        try:
            resp = await http.post(
                "/api/v0/chat_session/create",
                headers=headers,
                json={"character_id": None},
            )
            resp.raise_for_status()
            data = resp.json()
            session_id = data["data"]["biz_data"]["id"]
            logger.info("Created new session: %s", session_id)
            return session_id
        except Exception as e:
            fallback = str(uuid.uuid4())
            logger.warning("Session creation failed (%s), fallback UUID: %s", e, fallback)
            return fallback

    # ------------------------------------------------------------------
    # Chat completion (streaming)
    # ------------------------------------------------------------------

    async def stream_chat(
        self,
        prompt: str,
        session_id: Optional[str] = None,
        parent_message_id: Optional[str] = None,
        thinking_enabled: bool = False,
        search_enabled: bool = False,
    ) -> AsyncIterator[dict]:
        """
        Send a chat message and yield parsed SSE events.

        Each yielded dict:
            {"type": "text"|"thinking"|"done"|"error", "content": str}
        """
        http = await self._get_http()

        # Session
        if session_id is None:
            session_id = await self.create_session()
            if session_id is None:
                yield {"type": "error", "content": "Failed to create chat session"}
                return

        # Solve POW
        pow_header = await self._fetch_and_solve_pow()

        # Build request
        headers = self._common_headers()
        headers["cookie"] = self._cookie_header()
        if pow_header:
            headers["x-ds-pow-response"] = pow_header
        else:
            logger.warning("Proceeding without POW header — request may fail")

        payload = {
            "chat_session_id": session_id,
            "parent_message_id": parent_message_id,
            "prompt": prompt,
            "ref_file_ids": [],
            "thinking_enabled": thinking_enabled,
            "search_enabled": search_enabled,
            "preempt": False,
        }

        # Reset fragment type tracker
        self._current_type = "text"

        logger.info(
            "Sending chat: session=%s thinking=%s search=%s prompt_len=%d",
            session_id, thinking_enabled, search_enabled, len(prompt),
        )

        try:
            async with http.stream(
                "POST",
                "/api/v0/chat/completion",
                headers=headers,
                json=payload,
            ) as response:
                if response.status_code != 200:
                    body = await response.aread()
                    error_msg = body.decode(errors="replace")[:500]
                    logger.error("DeepSeek error %d: %s", response.status_code, error_msg)
                    yield {"type": "error", "content": f"HTTP {response.status_code}: {error_msg}"}
                    return

                # Read raw chunks and parse SSE
                buffer = ""
                async for raw_chunk in response.aiter_text():
                    buffer += raw_chunk
                    while "\n" in buffer:
                        line, buffer = buffer.split("\n", 1)
                        line = line.strip()
                        if not line:
                            continue

                        logger.debug("SSE raw line: %s", line[:300])

                        if not line.startswith("data:"):
                            continue

                        data_str = line[5:].strip()
                        if data_str == "[DONE]":
                            yield {"type": "done", "content": ""}
                            return

                        try:
                            event_data = json.loads(data_str)
                        except json.JSONDecodeError:
                            logger.debug("Non-JSON SSE: %s", data_str[:200])
                            continue

                        for parsed in self._parse_event(event_data):
                            yield parsed

                # Process remaining buffer
                if buffer.strip():
                    line = buffer.strip()
                    logger.debug("SSE remaining: %s", line[:300])
                    if line.startswith("data:"):
                        data_str = line[5:].strip()
                        if data_str != "[DONE]":
                            try:
                                event_data = json.loads(data_str)
                                for parsed in self._parse_event(event_data):
                                    yield parsed
                            except json.JSONDecodeError:
                                pass

                yield {"type": "done", "content": ""}

        except httpx.ReadTimeout:
            yield {"type": "error", "content": "Request timed out"}
        except Exception as e:
            logger.error("Stream error: %s", e, exc_info=True)
            yield {"type": "error", "content": f"Stream error: {str(e)}"}

    # ------------------------------------------------------------------
    # Event parsing  (DeepSeek web chat uses JSON-patch style SSE)
    # ------------------------------------------------------------------

    def _parse_event(self, data: dict) -> list:
        """
        Parse a single SSE event from DeepSeek web chat.

        DeepSeek web chat uses a JSON-patch style streaming format:

        1. Text token:
           {"v": "你好"}                          — simple string value = text chunk
           {"p": "response/fragments/-1/content", "v": "text"}  — append to fragment

        2. Initial fragment:
           {"p": "response/fragments", "o": "APPEND",
            "v": [{"content": "initial", "type": "RESPONSE"}]}

        3. Thinking (R1 mode):
           {"p": "response/fragments", "o": "APPEND",
            "v": [{"type": "THINKING", "content": "..."}]}
           or incremental: {"v": "thinking token"} after a THINKING fragment

        4. Status:
           {"p": "response/status", "o": "SET", "v": "FINISHED"}
           {"p": "response", "o": "BATCH", "v": [..., {"p":"quasi_status","v":"FINISHED"}]}
        """
        results = []
        path = data.get("p", "")
        op = data.get("o", "")
        val = data.get("v")

        # ---- Pattern 1: Simple text token {"v": "text"} ----
        if "p" not in data and "o" not in data and isinstance(val, str):
            if val:
                results.append({"type": self._current_type, "content": val})
            return results

        # ---- Pattern 2: Fragment append with content path ----
        if path == "response/fragments/-1/content" and isinstance(val, str):
            if val:
                results.append({"type": self._current_type, "content": val})
            return results

        # ---- Pattern 3: New fragment(s) ----
        if path == "response/fragments" and op == "APPEND" and isinstance(val, list):
            for fragment in val:
                frag_type = fragment.get("type", "RESPONSE")
                content = fragment.get("content", "")

                if frag_type == "THINKING":
                    self._current_type = "thinking"
                else:
                    self._current_type = "text"

                if content:
                    results.append({"type": self._current_type, "content": content})
            return results

        # ---- Pattern 4: Status FINISHED ----
        if path == "response/status" and val == "FINISHED":
            results.append({"type": "done", "content": "stop"})
            return results

        # ---- Pattern 5: Batch status updates ----
        if op == "BATCH" and isinstance(val, list):
            for item in val:
                if isinstance(item, dict):
                    if item.get("p") == "quasi_status" and item.get("v") == "FINISHED":
                        pass  # quasi_status precedes real FINISHED
            return results

        # ---- Pattern 6: OpenAI-like format (compatibility) ----
        if "choices" in data:
            for choice in data["choices"]:
                delta = choice.get("delta", {})
                content = delta.get("content", "")
                reasoning = delta.get("reasoning_content", "")
                finish_reason = choice.get("finish_reason")
                if reasoning:
                    results.append({"type": "thinking", "content": reasoning})
                elif content:
                    results.append({"type": "text", "content": content})
                if finish_reason == "stop":
                    results.append({"type": "done", "content": "stop"})
            return results

        return results

    # ------------------------------------------------------------------
    # Cleanup
    # ------------------------------------------------------------------

    async def close(self):
        if self._http and not self._http.is_closed:
            await self._http.aclose()
