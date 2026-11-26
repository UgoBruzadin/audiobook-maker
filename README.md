# audiobook-maker

Multi-voice audiobook generator from EPUBs with character identification, voice cloning, and style finetuning.

## Features

- **EPUB parsing** — Extract structured chapters with dialogue/narration detection
- **Speaker attribution** — LLM-powered character identification per line (who said what)
- **Voice cloning** — Clone character voices from reference audio (XTTS v2)
- **Multi-voice synthesis** — Different voices for narrator and each character
- **Style finetuning** — Tune delivery nuances per character (pace, emotion, tone)
- **Chaptered export** — M4B with chapter markers, MP3, or per-line WAV

## Pipeline

```
EPUB → Parse → Annotate (LLM) → Assign Voices → Synthesize → Export
```

## Web app (easiest)

A simple page: upload an EPUB, pick chapters, choose a narrator (or let an AI find the characters and
give each one a voice), preview, and download a chaptered M4B or MP3.

```bash
docker compose up --build          # then open http://localhost:7860
```

- Needs Docker; for GPU speed, the NVIDIA Container Toolkit (delete the `deploy:` block in
  `docker-compose.yml` to run on CPU).
- Everything lives in `./data` (projects, finished books, downloaded models).
- **Full cast** needs an LLM: set `ANTHROPIC_API_KEY` (default model `claude-opus-5-5`), or point
  `LLM_BASE_URL` / `LLM_MODEL` / `LLM_API_KEY` at any OpenAI-compatible server.
- Default voices come from Kokoro-82M (Apache-2.0). Add XTTS v2 with
  `docker compose build --build-arg EXTRAS=app,xtts` (XTTS's model license is non-commercial).

Without Docker: `pip install -e ".[app]"` (Python 3.10-3.11, plus ffmpeg), then run the app command
from `pyproject.toml` (`audiobook-maker-app`).

## Quick Start (CLI)

```bash
pixi install

# 1. Parse an EPUB
pixi run python -m audiobook_maker parse book.epub -o ./my_project

# 2. Annotate with speaker attribution
pixi run python -m audiobook_maker annotate ./my_project

# 3. Synthesize with voice map
pixi run python -m audiobook_maker synthesize ./my_project --voice-map voices.json

# 4. Export as M4B
pixi run python -m audiobook_maker export ./my_project --format m4b -o audiobook.m4b
```

## Project Structure

```
src/audiobook_maker/
├── parse/          # EPUB → structured chapters (ebooklib + BS4)
├── annotate/       # Character/narrator attribution per line (LLM)
├── voices/
│   ├── clone/      # Generate voice embeddings from clips (XTTS v2)
│   └── finetune/   # Style tuning per character
├── synthesize/     # Annotated script + voice map → audio
├── assemble/       # Chapters → M4B with metadata, pauses, transitions
├── app/            # Web UI (Gradio) and the pipeline it runs
└── __main__.py     # CLI orchestration
```

## Annotation Format

Each line in the annotated script:

```json
[
  {"speaker": "NARRATOR", "text": "The room fell silent.", "instruct": "Tense, measured narration"},
  {"speaker": "ELENA", "text": "I didn't expect to find you here.", "instruct": "Quiet authority, restrained anger"},
  {"speaker": "NARRATOR", "text": "He turned slowly.", "instruct": "Slow, deliberate pacing"}
]
```

## Tech Stack

| Component | Tool |
|-----------|------|
| EPUB parsing | ebooklib + BeautifulSoup4 |
| Sentence splitting | NLTK sent_tokenize |
| Speaker attribution | LLM (Claude via the Anthropic API, or any OpenAI-compatible API) |
| TTS engine | Kokoro-82M (app default), XTTS v2 (Coqui TTS), Qwen3-TTS |
| Audio export | FFmpeg + mutagen |

## Requirements

- Python 3.10
- CUDA GPU (for TTS)
- FFmpeg (for M4B export)
- OpenAI-compatible LLM server (for annotation)
