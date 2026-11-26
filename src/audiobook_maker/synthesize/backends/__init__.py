"""TTS backends. Importing registers each engine whose module loads (heavy libraries load on first use)."""

from .kokoro import KokoroEngine
from .xtts_v2 import XTTSv2Engine
from .qwen3_tts import Qwen3TTSEngine

__all__ = ["KokoroEngine", "XTTSv2Engine", "Qwen3TTSEngine"]
