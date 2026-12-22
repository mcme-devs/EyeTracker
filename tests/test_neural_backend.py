"""GPU provider selection, warm-up gating and runtime fallback of the gaze model."""

from __future__ import annotations

from types import SimpleNamespace
from typing import Any, Optional, Sequence

import numpy as np
import pytest

from eye_tracker.neural_gaze import AI_MAX_LATENCY_MS, NeuralGazeEstimator


class _FakeClock:
    """Each run advances time by `step_ms`; the clock is read before and after each run."""

    def __init__(self) -> None:
        self.now = 0.0

    def __call__(self) -> float:
        return self.now


class _FakeSession:
    def __init__(
        self,
        providers: Sequence[str],
        clock: _FakeClock,
        run_ms: float,
        fail_on_run: Optional[int] = None,
    ) -> None:
        self._providers = list(providers)
        self._clock = clock
        self._run_ms = run_ms
        self._fail_on_run = fail_on_run
        self.run_calls = 0

    def get_providers(self) -> list[str]:
        return self._providers

    def get_inputs(self) -> list[Any]:
        return [SimpleNamespace(name="input", shape=[1, 3, 448, 448])]

    def get_outputs(self) -> list[Any]:
        return [SimpleNamespace(name="yaw"), SimpleNamespace(name="pitch")]

    def run(self, _names: Any, _feeds: Any) -> list[np.ndarray]:
        self.run_calls += 1
        if self._fail_on_run is not None and self.run_calls >= self._fail_on_run:
            raise RuntimeError("device lost")
        self._clock.now += self._run_ms / 1000.0
        logits = np.zeros((1, 90), dtype=np.float32)
        logits[0, 45] = 10.0
        return [logits, logits]


def _build(
    platform: str,
    available: Sequence[str],
    run_ms: float = 10.0,
    gpu_session_fails: bool = False,
    fail_on_run: Optional[int] = None,
) -> tuple[NeuralGazeEstimator, list[list[str]], list[_FakeSession]]:
    clock = _FakeClock()
    requested: list[list[str]] = []
    sessions: list[_FakeSession] = []

    def factory(_path: str, sess_options: Any = None, providers: Sequence[str] = ()) -> _FakeSession:
        requested.append(list(providers))
        if gpu_session_fails and providers != ["CPUExecutionProvider"]:
            raise RuntimeError("provider init failed")
        session = _FakeSession(providers, clock, run_ms, fail_on_run)
        sessions.append(session)
        return session

    est = NeuralGazeEstimator(
        "unused.onnx",
        platform=platform,
        available_providers=available,
        session_factory=factory,
        clock=clock,
    )
    return est, requested, sessions


def test_linux_uses_webgpu() -> None:
    est, requested, _ = _build("linux", ["WebGpuExecutionProvider", "CPUExecutionProvider"])
    assert requested[0] == ["WebGpuExecutionProvider", "CPUExecutionProvider"]
    assert est.backend_label == "GPU (WebGPU)"
    assert est.ai_enabled and est.disabled_reason is None


def test_windows_uses_directml() -> None:
    est, requested, _ = _build("win32", ["DmlExecutionProvider", "CPUExecutionProvider"])
    assert requested[0] == ["DmlExecutionProvider", "CPUExecutionProvider"]
    assert est.backend_label == "GPU (DirectML)"
    assert est.ai_enabled


def test_missing_gpu_provider_runs_on_cpu_with_ai_off() -> None:
    est, requested, sessions = _build("linux", ["CPUExecutionProvider"])
    assert requested == [["CPUExecutionProvider"]]
    assert est.backend_label == "CPU"
    assert not est.ai_enabled and est.disabled_reason == "no_gpu"
    assert sessions[0].run_calls == 0  # no warm-up cost on CPU-only machines


def test_gpu_session_failure_reopens_on_cpu() -> None:
    est, requested, _ = _build(
        "win32", ["DmlExecutionProvider", "CPUExecutionProvider"], gpu_session_fails=True
    )
    assert requested == [["DmlExecutionProvider", "CPUExecutionProvider"], ["CPUExecutionProvider"]]
    assert est.backend_label == "CPU"
    assert not est.ai_enabled and est.disabled_reason == "no_gpu"


def test_slow_gpu_keeps_ai_off() -> None:
    est, _, _ = _build(
        "linux", ["WebGpuExecutionProvider", "CPUExecutionProvider"], run_ms=AI_MAX_LATENCY_MS + 5
    )
    assert est.backend_label == "GPU (WebGPU)"
    assert est.latency_ms == pytest.approx(AI_MAX_LATENCY_MS + 5)
    assert not est.ai_enabled and est.disabled_reason == "slow"


def test_fast_gpu_estimates_gaze() -> None:
    est, _, _ = _build("linux", ["WebGpuExecutionProvider", "CPUExecutionProvider"], run_ms=15.0)
    assert est.latency_ms == pytest.approx(15.0)
    result = est.estimate_from_crop_bgr(np.zeros((120, 100, 3), dtype=np.uint8))
    assert result is not None
    yaw, pitch = result
    assert yaw == pytest.approx(0.0, abs=1e-3) and pitch == pytest.approx(0.0, abs=1e-3)


def test_ai_off_estimate_returns_none() -> None:
    est, _, sessions = _build("linux", ["CPUExecutionProvider"])
    assert est.estimate_from_crop_bgr(np.zeros((120, 100, 3), dtype=np.uint8)) is None
    assert sessions[0].run_calls == 0


def test_runtime_error_turns_ai_off_for_the_session() -> None:
    # Warm-up uses runs 1-13; the first real estimate (run 14) fails.
    est, _, sessions = _build(
        "linux", ["WebGpuExecutionProvider", "CPUExecutionProvider"], fail_on_run=14
    )
    assert est.ai_enabled
    crop = np.zeros((120, 100, 3), dtype=np.uint8)
    assert est.estimate_from_crop_bgr(crop) is None
    assert not est.ai_enabled and est.disabled_reason == "error"
    calls_after_failure = sessions[0].run_calls
    assert est.estimate_from_crop_bgr(crop) is None
    assert sessions[0].run_calls == calls_after_failure
