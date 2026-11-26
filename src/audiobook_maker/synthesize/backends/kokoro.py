"""
Kokoro-82M backend (Apache-2.0 weights).

Preset voices (no cloning), fast on a small GPU and usable on CPU. VoiceConfig.ref_audio (or
description) holds the voice id, e.g. "af_heart" (US female) or "bm_george" (UK male); the first
letter picks the accent pipeline. Kokoro has no instruct control, so `style` is ignored.
"""

import numpy as np

from ..engine import TTSEngine, VoiceConfig, register_engine

# id -> label, for UIs. Grades from the Kokoro model card; best first.
VOICES = {
    "af_heart": "Heart (US female, warm)",
    "af_bella": "Bella (US female, bright)",
    "af_nicole": "Nicole (US female, soft)",
    "af_sarah": "Sarah (US female)",
    "af_aoede": "Aoede (US female)",
    "af_kore": "Kore (US female)",
    "af_nova": "Nova (US female)",
    "af_sky": "Sky (US female, young)",
    "am_michael": "Michael (US male)",
    "am_fenrir": "Fenrir (US male, deep)",
    "am_puck": "Puck (US male, lively)",
    "am_adam": "Adam (US male)",
    "am_eric": "Eric (US male)",
    "am_liam": "Liam (US male, young)",
    "am_onyx": "Onyx (US male, low)",
    "bf_emma": "Emma (UK female)",
    "bf_isabella": "Isabella (UK female)",
    "bf_alice": "Alice (UK female)",
    "bf_lily": "Lily (UK female)",
    "bm_george": "George (UK male)",
    "bm_fable": "Fable (UK male)",
    "bm_lewis": "Lewis (UK male)",
    "bm_daniel": "Daniel (UK male)",
}
DEFAULT_VOICE = "af_heart"


@register_engine("kokoro")
class KokoroEngine(TTSEngine):
    """Kokoro-82M with preset voices."""

    def __init__(self):
        self._pipes = {}
        self._device = None

    @property
    def name(self) -> str:
        return "kokoro"

    @property
    def sample_rate(self) -> int:
        return 24000

    def load(self, device: str | None = None, **kwargs) -> None:
        import torch
        from kokoro import KPipeline

        self._device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self._KPipeline = KPipeline
        self._pipe("a")

    def _pipe(self, lang: str):
        if lang not in self._pipes:
            self._pipes[lang] = self._KPipeline(lang_code=lang, device=self._device)
        return self._pipes[lang]

    def synthesize(self, text: str, voice: VoiceConfig, language: str = "en", speed: float = 1.0) -> np.ndarray:
        voice_id = voice.ref_audio or voice.description or DEFAULT_VOICE
        if voice_id not in VOICES and "/" not in voice_id:
            voice_id = DEFAULT_VOICE
        lang = voice_id[0] if voice_id[0] in "ab" else "a"
        parts = [np.asarray(audio, dtype=np.float32)
                 for _, _, audio in self._pipe(lang)(text, voice=voice_id, speed=speed, split_pattern=r"\n+")
                 if audio is not None]
        return np.concatenate(parts) if parts else np.zeros(0, dtype=np.float32)

    def is_loaded(self) -> bool:
        return bool(self._pipes)
