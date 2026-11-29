"""Streaming `/v1/completions` server for the Muse grader contract.

The grader sends a token-ID prompt with `temperature=0`, `stream=True`,
`return_token_ids=True` and `stream_options.include_usage=True`, and expects
`text/event-stream` with the echoed prompt IDs, delta token IDs, matching usage
and a terminating `[DONE]`.
"""

from __future__ import annotations

import asyncio
import json
import os
import socket
import time
from typing import Any

from aiohttp import web

from muse.detokenize import DECODE_OPTIONS, IncrementalDetokenizer
from muse.service import EngineService
from resin import SamplingParams

MODEL_ALIAS = "muse-grading"
DEFAULT_STOP_TOKEN_IDS = (200001, 200008)
SSE_HEADERS = {
    "Content-Type": "text/event-stream",
    "Cache-Control": "no-cache",
    "Connection": "keep-alive",
    "X-Accel-Buffering": "no",
}


class RequestError(ValueError):
    """An invalid completion request body."""


def _token_ids(value: Any, name: str, limit: int) -> list[int]:
    if not isinstance(value, list) or not value:
        raise RequestError(f"{name} must be a non-empty array of token IDs")
    if len(value) > limit:
        raise RequestError(f"{name} exceeds {limit} tokens")
    for token in value:
        if type(token) is not int or token < 0:
            raise RequestError(f"{name} must contain non-negative integers")
    return list(value)


class CompletionServer:
    def __init__(
        self,
        service: EngineService,
        tokenizer: Any,
        *,
        model: str = MODEL_ALIAS,
        max_prompt_tokens: int = 16384,
        max_output_tokens: int = 16384,
        served_names: tuple[str, ...] = (),
    ) -> None:
        self.service = service
        self.tokenizer = tokenizer
        self.model = model
        self.max_prompt_tokens = max_prompt_tokens
        self.max_output_tokens = max_output_tokens
        self.served_names = {model, *served_names}
        self.started = time.time()
        self._requests = 0

    # --------------------------------------------------------------- routing

    def application(self) -> web.Application:
        app = web.Application(client_max_size=64 * 1024 * 1024)
        app.router.add_post("/v1/completions", self.completions)
        app.router.add_get("/health", self.health)
        app.router.add_get("/v1/models", self.models)
        app.router.add_get("/metrics", self.metrics)
        for path in ("/reset_prefix_cache", "/flush_cache", "/v1/reset_prefix_cache"):
            app.router.add_post(path, self.reset_prefix_cache)
        return app

    async def health(self, _request: web.Request) -> web.Response:
        failure = self.service.failed
        if failure is not None:
            return web.json_response(
                {"status": "failed", "error": repr(failure)}, status=503
            )
        engine = self.service.engine
        return web.json_response(
            {
                "status": "ok",
                "model": self.model,
                "uptime_s": round(time.time() - self.started, 3),
                "requests": self._requests,
                "active": engine.active_request_count,
                "prefix_cache": self.service.prefix_cache,
            }
        )

    async def models(self, _request: web.Request) -> web.Response:
        return web.json_response(
            {
                "object": "list",
                "data": [
                    {"id": name, "object": "model", "owned_by": "muse-glimmer-resin"}
                    for name in sorted(self.served_names)
                ],
            }
        )

    async def metrics(self, _request: web.Request) -> web.Response:
        engine = self.service.engine
        lines = [
            f"muse_requests_total {self._requests}",
            f"muse_active_requests {engine.active_request_count}",
            f"muse_ready_requests {engine.ready_request_count}",
        ]
        stats = engine.prefix_cache_stats
        if stats is not None:
            entries, hits, misses, evictions = stats
            lines += [
                f"muse_prefix_cache_entries {entries}",
                f"muse_prefix_cache_hits {hits}",
                f"muse_prefix_cache_misses {misses}",
                f"muse_prefix_cache_evictions {evictions}",
            ]
        free = engine.cache_free_parent_count
        if free is not None:
            lines.append(f"muse_cache_free_slabs {free}")
        return web.Response(text="\n".join(lines) + "\n", content_type="text/plain")

    async def reset_prefix_cache(self, _request: web.Request) -> web.Response:
        await self.service.clear_prefix_cache()
        return web.json_response({"success": True})

    # ------------------------------------------------------------ completions

    def _parse(self, body: Any) -> tuple[list[int], int, SamplingParams]:
        if not isinstance(body, dict):
            raise RequestError("request body must be an object")
        model = body.get("model")
        if model is not None and model not in self.served_names:
            raise RequestError(f"unknown model {model!r}")
        prompt = body.get("prompt")
        if isinstance(prompt, str):
            raise RequestError("this server accepts token-ID prompts only")
        prompt_ids = _token_ids(prompt, "prompt", self.max_prompt_tokens)
        if body.get("n", 1) != 1:
            raise RequestError("only n=1 is supported")
        if body.get("best_of", 1) not in (1, None):
            raise RequestError("best_of is not supported")
        if body.get("echo"):
            raise RequestError("echo is not supported")
        max_tokens = body.get("max_tokens", 16)
        if (
            isinstance(max_tokens, bool)
            or not isinstance(max_tokens, int)
            or not 0 < max_tokens <= self.max_output_tokens
        ):
            raise RequestError(f"max_tokens must be in 1..{self.max_output_tokens}")
        temperature = body.get("temperature", 0.0)
        if not isinstance(temperature, (int, float)) or temperature < 0:
            raise RequestError("temperature must be a non-negative number")
        top_p = body.get("top_p", 1.0)
        if not isinstance(top_p, (int, float)) or not 0 < top_p <= 1:
            raise RequestError("top_p must be in (0, 1]")
        top_k = body.get("top_k")
        if top_k is not None and (
            isinstance(top_k, bool) or not isinstance(top_k, int) or top_k == 0
        ):
            raise RequestError("top_k must be a non-zero integer or null")
        stops = body.get("stop_token_ids")
        stop_token_ids = (
            tuple(DEFAULT_STOP_TOKEN_IDS)
            if stops is None
            else tuple(_token_ids(stops, "stop_token_ids", 64))
        )
        seed = body.get("seed")
        if seed is not None and (isinstance(seed, bool) or not isinstance(seed, int)):
            raise RequestError("seed must be an integer or null")
        sampling = SamplingParams(
            max_output_tokens=max_tokens,
            stop_token_ids=stop_token_ids,
            temperature=float(temperature),
            top_p=float(top_p),
            top_k=None if top_k is None or top_k < 0 else top_k,
            seed=seed,
        )
        return prompt_ids, max_tokens, sampling

    async def completions(self, request: web.Request) -> web.StreamResponse:
        try:
            body = await request.json()
            prompt_ids, max_tokens, sampling = self._parse(body)
        except RequestError as error:
            return web.json_response(
                {"error": {"message": str(error), "type": "invalid_request_error"}},
                status=400,
            )
        except (ValueError, UnicodeDecodeError):
            return web.json_response(
                {"error": {"message": "malformed JSON body", "type": "invalid_request_error"}},
                status=400,
            )
        if not isinstance(body.get("stream"), bool) or not body["stream"]:
            return web.json_response(
                {
                    "error": {
                        "message": "this server streams; set stream=true",
                        "type": "invalid_request_error",
                    }
                },
                status=400,
            )
        self._requests += 1
        return await self._stream(request, prompt_ids, max_tokens, sampling)

    async def _stream(
        self,
        request: web.Request,
        prompt_ids: list[int],
        max_tokens: int,
        sampling: SamplingParams,
    ) -> web.StreamResponse:
        stop_ids = set(sampling.stop_token_ids)
        try:
            request_id, state = await self.service.submit(prompt_ids, sampling)
        except Exception as error:  # noqa: BLE001 - admission failure
            return web.json_response(
                {"error": {"message": repr(error), "type": "server_error"}}, status=503
            )

        response = web.StreamResponse(headers=SSE_HEADERS)
        response.enable_chunked_encoding()
        await response.prepare(request)
        _disable_nagle(request)
        identifier = f"cmpl-{request_id}"
        created = int(time.time())
        header = {
            "id": identifier,
            "object": "text_completion",
            "created": created,
            "model": self.model,
            "choices": [{"index": 0, "prompt_token_ids": prompt_ids, "text": ""}],
        }
        # Echoing the prompt before the first token keeps its serialization off
        # the time-to-first-token path.
        await response.write(b"data: " + json.dumps(header).encode() + b"\n\n")

        detokenizer = IncrementalDetokenizer(self.tokenizer, prompt_ids)
        emitted: list[int] = []
        finish_reason: str | None = None
        try:
            while finish_reason is None:
                token_id, finished, reason = await state.queue.get()
                emitted.append(token_id)
                visible = token_id not in stop_ids
                delta = detokenizer.feed([token_id]) if visible else ""
                if not finished:
                    chunk = {
                        "id": identifier,
                        "object": "text_completion",
                        "created": created,
                        "model": self.model,
                        "choices": [
                            {"index": 0, "token_ids": [token_id], "text": delta}
                        ],
                    }
                    await response.write(
                        b"data: " + json.dumps(chunk).encode() + b"\n\n"
                    )
                    continue
                finish_reason = reason or ("stop" if not visible else "length")
                tail = [token_id]
                extra = self._reconcile(state, emitted, stop_ids, detokenizer)
                tail.extend(extra)
                emitted.extend(extra)
                final_text = delta + detokenizer.finish()
                usage = {
                    "prompt_tokens": len(prompt_ids),
                    "completion_tokens": len(emitted),
                    "total_tokens": len(prompt_ids) + len(emitted),
                }
                chunk = {
                    "id": identifier,
                    "object": "text_completion",
                    "created": created,
                    "model": self.model,
                    "choices": [
                        {
                            "index": 0,
                            "token_ids": tail,
                            "text": final_text,
                            "finish_reason": finish_reason,
                        }
                    ],
                    "usage": usage,
                }
                await response.write(b"data: " + json.dumps(chunk).encode() + b"\n\n")
            await response.write(b"data: [DONE]\n\n")
        except (ConnectionResetError, asyncio.CancelledError):
            raise
        finally:
            self.service.release(request_id)
        await response.write_eof()
        return response

    @staticmethod
    def _reconcile(
        state: Any,
        emitted: list[int],
        stop_ids: set[int],
        detokenizer: IncrementalDetokenizer,
    ) -> list[int]:
        """Add any tokens the Engine committed but did not stream as events."""

        lease = state.lease
        if lease is None:
            return []
        try:
            result = list(lease.take_result())
        except Exception:  # noqa: BLE001 - already consumed or cancelled
            return []
        if len(result) <= len(emitted):
            return []
        extra = result[len(emitted) :]
        for token in extra:
            if token not in stop_ids:
                detokenizer.feed([token])
        return extra


def _disable_nagle(request: web.Request) -> None:
    transport = request.transport
    if transport is None:
        return
    raw = transport.get_extra_info("socket")
    if raw is None:
        return
    try:
        raw.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
    except OSError:
        pass


def load_tokenizer(checkpoint: str) -> Any:
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(
        checkpoint, local_files_only=True, trust_remote_code=False
    )
    # Warm the Rust decoder so the first request pays no initialization cost.
    tokenizer.decode([0, 1, 2], **DECODE_OPTIONS)
    return tokenizer


async def serve(
    server: CompletionServer, *, host: str = "0.0.0.0", port: int = 8000
) -> web.AppRunner:
    runner = web.AppRunner(
        server.application(), access_log=None, keepalive_timeout=600.0
    )
    await runner.setup()
    site = web.TCPSite(runner, host, port, backlog=4096, reuse_address=True)
    await site.start()
    return runner


def environment_flag(name: str, default: bool = False) -> bool:
    value = os.environ.get(name)
    if value is None:
        return default
    return value.strip().lower() in {"1", "true", "yes", "on"}


__all__ = [
    "DEFAULT_STOP_TOKEN_IDS",
    "MODEL_ALIAS",
    "CompletionServer",
    "RequestError",
    "environment_flag",
    "load_tokenizer",
    "serve",
]
