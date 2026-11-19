"""Bounded alignment stream. Use a context manager for early termination."""

from __future__ import annotations

from dataclasses import replace
from queue import Empty, Full, Queue
from threading import Event, Lock, Thread

from prama._sclite_client import ScliteClient, ScliteResult, _decode
from prama._sclite_types import ScliteError, ScliteRecord, _record_counts


class _State:
    def __init__(self):
        self.queue: Queue[ScliteRecord] = Queue(maxsize=16)
        self.cancel = Event()
        self.done = Event()
        self.result: ScliteResult | None = None
        self.error: BaseException | None = None

    def deliver(self, event):
        while not self.cancel.is_set():
            try:
                self.queue.put(event, timeout=0.05)
                return
            except Full:
                pass
        raise ScliteError("alignment cancelled")


def _native_stream(state, client, ref, hyp, kwargs):
    import ctypes

    from prama._sclite_native import CCounts, RecordCallback

    sequence = 0

    def notify(_user, pointer, group, utterance):
        nonlocal sequence
        if state.cancel.is_set():
            return 1
        try:
            with ScliteResult(
                client._lib, client._ctx, pointer, [], borrowed=True
            ) as view:
                item = view.utterance(group, utterance)
                tokens = tuple(view.tokens(group, utterance))
                name, raw = ctypes.c_char_p(), CCounts()
                if client._lib.sclite_result_group_summary(
                    pointer, group, ctypes.byref(name), ctypes.byref(raw)
                ):
                    raise ScliteError("cannot read streaming group")
                event = ScliteRecord(
                    sequence,
                    group,
                    utterance,
                    _decode(name.value),
                    item,
                    tokens,
                    _record_counts(tokens),
                    view.summary(),
                )
            state.deliver(event)
            sequence += 1
            return 0
        except BaseException as exc:
            state.error = exc
            return 1

    return client.align_texts(ref, hyp, **kwargs, _callback=RecordCallback(notify))


def _produce(state, lib_path, backend, ref, hyp, kwargs):
    try:
        with ScliteClient(lib_path, backend=backend) as client:
            if client._use_python_stream():
                from prama._python_sclite.backend import score

                state.result = score(
                    ref,
                    hyp,
                    **kwargs,
                    deliver=state.deliver,
                    cancelled=state.cancel.is_set,
                )
            else:
                state.result = _native_stream(state, client, ref, hyp, kwargs)
    except BaseException as exc:
        if state.error is None:
            state.error = exc
    finally:
        state.done.set()


class ScliteStream:
    """Lazy producer; result() is available after iterator exhaustion.

    close() cancels and joins the producer. Events are detached Python values;
    the native final result is owned by this stream and closes with it.
    """

    def __init__(self, lib_path, ref, hyp, *, backend="auto", **kwargs):
        self._state = _State()
        if kwargs.get("options") is not None:
            kwargs["options"] = replace(kwargs["options"])
        self._args = (self._state, lib_path, backend, ref, hyp, kwargs)
        self._thread: Thread | None = None
        self._closed = False
        self._exhausted = False
        self._lock = Lock()
        self._close_lock = Lock()

    def __enter__(self) -> ScliteStream:
        if self._closed:
            raise ScliteError("stream is closed")
        return self

    def __exit__(self, *_):
        self.close()

    def __iter__(self) -> ScliteStream:
        return self

    def __next__(self) -> ScliteRecord:
        with self._lock:
            if self._closed:
                raise ScliteError("stream is closed")
            if self._exhausted:
                raise StopIteration
            if self._thread is None:
                self._thread = Thread(
                    target=_produce, args=self._args, name="prama-sclite"
                )
                self._thread.start()
                self._args = None
        while not self._state.cancel.is_set():
            try:
                return self._state.queue.get(timeout=0.05)
            except Empty:
                if self._state.done.is_set():
                    if self._state.error is not None:
                        raise self._state.error
                    self._exhausted = True
                    raise StopIteration
        raise ScliteError("stream is closed")

    def result(self) -> ScliteResult:
        if self._closed or not self._exhausted:
            raise ScliteError("final result requires an exhausted, open stream")
        if self._state.error:
            raise self._state.error
        assert self._state.result is not None
        return self._state.result

    def close(self) -> None:
        with self._close_lock:
            self._close()

    def _close(self):
        with self._lock:
            if self._closed:
                return
            self._closed = True
            self._state.cancel.set()
            thread = self._thread
        if thread is not None:
            thread.join()
        if self._state.result is not None:
            self._state.result.close()
        while True:
            try:
                self._state.queue.get_nowait()
            except Empty:
                break
        self._args = None
        self._state.error = None

    def __del__(self):
        try:
            self.close()
        except Exception:
            pass
