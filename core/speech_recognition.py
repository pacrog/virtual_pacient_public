from __future__ import annotations

import asyncio
import logging
import os
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Optional, Protocol, Tuple

logger = logging.getLogger(__name__)

_CUDNN_DLL_DIRS = [
    # nvidia-cudnn-cu12 installed to non-standard location on D: drive
    r"D:\py_libs\nvidia\cudnn\bin",
    r"D:\py_libs\nvidia\cublas\bin",
]


def _register_cudnn_dlls() -> None:
    """Register cuDNN/cuBLAS DLL directories on Windows so ctranslate2 finds them."""
    if not hasattr(os, "add_dll_directory"):
        return
    for dll_dir in _CUDNN_DLL_DIRS:
        if Path(dll_dir).is_dir():
            os.add_dll_directory(dll_dir)
            logger.debug("Registered DLL dir: %s", dll_dir)


class SpeechRecognizer(Protocol):
    async def transcribe(self, audio_path: Path) -> str:
        """Convert audio file to text."""


@dataclass
class DummySpeechRecognizer:
    """Returns predefined stub text — for tests only."""

    default_text: str = "Голосовое сообщение"

    async def transcribe(self, audio_path: Path) -> str:
        return self.default_text


@dataclass
class WhisperSpeechRecognizer:
    """Speech recognizer backed by faster-whisper (CTranslate2)."""

    model_size: str = "large-v2"
    device: str = "cuda"
    compute_type: str = "float16"
    language: str = "ru"
    _model: Any = field(init=False, repr=False)

    def __post_init__(self) -> None:
        if self.device == "cuda" and sys.platform == "win32":
            _register_cudnn_dlls()
        try:
            from faster_whisper import WhisperModel
        except ImportError as exc:
            raise ImportError(
                "faster-whisper package is required. Install it with: pip install faster-whisper"
            ) from exc
        logger.info("Loading Whisper model '%s' on %s (%s)...", self.model_size, self.device, self.compute_type)
        self._model = WhisperModel(self.model_size, device=self.device, compute_type=self.compute_type)
        logger.info("Whisper model loaded.")

    async def transcribe(self, audio_path: Path) -> str:
        loop = asyncio.get_event_loop()
        return await loop.run_in_executor(None, self._transcribe_sync, audio_path)

    def _transcribe_sync(self, audio_path: Path) -> str:
        segments, _ = self._model.transcribe(
            str(audio_path),
            language=self.language,
            beam_size=5,
        )
        return " ".join(seg.text for seg in segments).strip()


def build_speech_recognizer(settings: Any) -> Tuple[Optional[SpeechRecognizer], Optional[str]]:
    """Instantiate configured recognizer from Settings object.

    Returns (recognizer, error_message). Either value may be None.
    """
    backend = (settings.speech_recognizer or "").strip().lower()

    if backend in ("", "off", "none", "disabled"):
        return None, None

    if backend == "dummy":
        return DummySpeechRecognizer(), None

    if backend == "whisper":
        try:
            recognizer = WhisperSpeechRecognizer(
                model_size=settings.whisper_model_size,
                device=settings.whisper_device,
                compute_type=settings.whisper_compute_type,
                language=settings.whisper_language,
            )
        except Exception as exc:
            return None, f"Не удалось загрузить Whisper: {exc}"
        return recognizer, None

    return None, f"Неизвестный SPEECH_RECOGNIZER='{backend}'"
