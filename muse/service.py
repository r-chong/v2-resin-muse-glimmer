"""Drive one Resin Engine from a dedicated thread for an asyncio frontend."""

from __future__ import annotations

import asyncio
import threading
from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Any

from resin import Engine, SamplingParams


@dataclass(slots=True)
class Submission:
    token_ids: Sequence[int]
    sampling_params: SamplingParams
    future: asyncio.Future


@dataclass(slots=True)
class StreamState:
    """Per-request delivery state owned by the asyncio event loop."""

    queue: asyncio.Queue = field(default_factory=asyncio.Queue)
    lease: Any = None


class EngineService:
    """Own the Engine loop and hand token events to asyncio consumers.

    The Engine is synchronous and single-threaded by design. One worker thread
    submits admissions and drives `step()`; every produced event is forwarded to
    the event loop in one batched callback per step so the HTTP layer never
    blocks the forward pass.
    """

    def __init__(
        self,
        runner: Any,
        *,
        context_length: int,
        max_running_requests: int,
        prefix_cache: bool,
        scheduler_config: Any = None,
        enable_overlap: bool = True,
        enable_metrics: bool = True,
        idle_sleep_seconds: float = 0.0005,
    ) -> None:
        self._engine = Engine(
            runner,
            context_length=context_length,
            max_running_requests=max_running_requests,
            prefix_cache=prefix_cache,
            scheduler_config=scheduler_config,
            enable_overlap=enable_overlap,
            enable_metrics=enable_metrics,
        )
        self.runner = runner
        self.prefix_cache = prefix_cache
        self._loop: asyncio.AbstractEventLoop | None = None
        self._pending: list[Submission] = []
        self._control: list[tuple[str, asyncio.Future]] = []
        self._lock = threading.Lock()
        self._wake = threading.Event()
        self._stop = False
        self._idle_sleep = idle_sleep_seconds
        self._streams: dict[int, StreamState] = {}
        self._thread = threading.Thread(
            target=self._run, name="muse-engine", daemon=True
        )
        self._error: BaseException | None = None

    # ------------------------------------------------------------- lifecycle

    def start(self) -> None:
        self._loop = asyncio.get_running_loop()
        self._thread.start()

    async def close(self) -> None:
        self._stop = True
        self._wake.set()
        await asyncio.get_running_loop().run_in_executor(None, self._thread.join, 30.0)

    @property
    def engine(self) -> Engine:
        return self._engine

    @property
    def failed(self) -> BaseException | None:
        return self._error

    # ----------------------------------------------------------- submission

    async def submit(
        self, token_ids: Sequence[int], sampling_params: SamplingParams
    ) -> tuple[int, StreamState]:
        """Admit one request and return its id with its delivery state."""

        loop = asyncio.get_running_loop()
        future: asyncio.Future = loop.create_future()
        with self._lock:
            self._pending.append(Submission(token_ids, sampling_params, future))
        self._wake.set()
        return await future

    async def clear_prefix_cache(self) -> None:
        loop = asyncio.get_running_loop()
        future: asyncio.Future = loop.create_future()
        with self._lock:
            self._control.append(("clear_prefix_cache", future))
        self._wake.set()
        await future

    def release(self, request_id: int) -> None:
        self._streams.pop(request_id, None)

    # --------------------------------------------------------- worker thread

    def _admit(self) -> None:
        with self._lock:
            pending, self._pending = self._pending, []
            control, self._control = self._control, []
        loop = self._loop
        assert loop is not None
        for submission in pending:
            try:
                lease = self._engine.submit(
                    submission.token_ids, sampling_params=submission.sampling_params
                )
            except Exception as error:  # noqa: BLE001 - reported to the caller
                loop.call_soon_threadsafe(_set_exception, submission.future, error)
                continue
            state = StreamState(lease=lease)
            self._streams[lease.request_id] = state
            loop.call_soon_threadsafe(
                _set_result, submission.future, (lease.request_id, state)
            )
        for name, future in control:
            try:
                if name == "clear_prefix_cache":
                    self._engine.clear_prefix_cache()
                loop.call_soon_threadsafe(_set_result, future, None)
            except Exception as error:  # noqa: BLE001
                loop.call_soon_threadsafe(_set_exception, future, error)

    def _dispatch(self, events: list[tuple[int, int, bool, str | None]]) -> None:
        """Runs on the event loop: fan one step's events out to their streams."""

        for request_id, token_id, finished, reason in events:
            state = self._streams.get(request_id)
            if state is not None:
                state.queue.put_nowait((token_id, finished, reason))

    def _run(self) -> None:
        loop = self._loop
        assert loop is not None
        try:
            while not self._stop:
                self._admit()
                if not self._engine.has_work():
                    self._wake.wait(0.05)
                    self._wake.clear()
                    continue
                events = self._engine.step()
                if events:
                    loop.call_soon_threadsafe(
                        self._dispatch,
                        [
                            (
                                event.request_id,
                                event.token_id,
                                event.finished,
                                event.finish_reason,
                            )
                            for event in events
                        ],
                    )
        except BaseException as error:  # noqa: BLE001 - surface to /health
            self._error = error
        finally:
            try:
                self._engine.close()
            except Exception:  # noqa: BLE001
                pass


def _set_result(future: asyncio.Future, value: Any) -> None:
    if not future.done():
        future.set_result(value)


def _set_exception(future: asyncio.Future, error: BaseException) -> None:
    if not future.done():
        future.set_exception(error)


__all__ = ["EngineService", "StreamState", "Submission"]
