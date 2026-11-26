"""The app's pipeline, independent of the UI: parse -> script -> synthesize -> assemble -> export.

Each book gets a project folder under DATA_DIR/projects/<id>/ with the same files the CLI writes
(parsed_book.json, annotated_script.json, audio/, chapters/), so the CLI can pick up where the app stopped.
"""

from __future__ import annotations

import importlib.util
import json
import os
import shutil
import uuid
from collections import Counter
from dataclasses import asdict
from pathlib import Path

DATA_DIR = Path(os.environ.get("DATA_DIR", "./data")).resolve()
NARRATOR = "NARRATOR"

ENGINES = {  # engine -> python module it needs
    "kokoro": "kokoro",
    "xtts_v2": "TTS",
    "qwen3_tts": "transformers",
}


def available_engines() -> list[str]:
    return [e for e, mod in ENGINES.items() if importlib.util.find_spec(mod) is not None]


def new_project(epub_path: str) -> tuple[Path, dict]:
    """Copy the EPUB into a fresh project and parse it. Returns (project dir, parsed book dict)."""
    from ..parse import parse_epub

    project = DATA_DIR / "projects" / uuid.uuid4().hex[:10]
    project.mkdir(parents=True)
    src = project / "book.epub"
    shutil.copy(epub_path, src)
    book = parse_epub(src)
    data = {
        "title": book.title or Path(epub_path).stem,
        "author": book.author or "Unknown",
        "chapters": [
            {
                "index": ch.index,
                "title": ch.title,
                "paragraphs": [
                    {"text": p.text, "is_dialogue": p.is_dialogue, "is_emphasis": p.is_emphasis,
                     "is_blockquote": p.is_blockquote}
                    for p in ch.paragraphs
                ],
            }
            for ch in book.chapters
        ],
    }
    (project / "parsed_book.json").write_text(json.dumps(data, indent=2, ensure_ascii=False))
    return project, data


def chapter_label(ch: dict) -> str:
    words = sum(len(p["text"].split()) for p in ch["paragraphs"])
    return f"{ch['index'] + 1}. {ch.get('title') or 'Untitled'} ({words:,} words)"


def select_chapters(book: dict, labels: list[str]) -> dict:
    keep = set(labels)
    return {**book, "chapters": [c for c in book["chapters"] if chapter_label(c) in keep]}


def narrator_script(book: dict):
    """One narrator reads everything: no LLM needed."""
    from ..annotate.annotator import ScriptEntry

    return [
        ScriptEntry(speaker=NARRATOR, text=p["text"], instruct="", chapter_index=ch["index"], paragraph_index=i)
        for ch in book["chapters"]
        for i, p in enumerate(ch["paragraphs"])
        if p["text"].strip()
    ]


def cast_script(book: dict, provider: str, model: str, base_url: str, api_key: str, review: bool = True):
    """Full cast: the LLM attributes every line to the narrator or a character."""
    from ..annotate import AnnotationConfig, annotate_book, review_script

    api_key = api_key or os.environ.get("LLM_API_KEY", "")
    if provider == "anthropic" and api_key:
        os.environ["ANTHROPIC_API_KEY"] = api_key
    config = AnnotationConfig(provider=provider, llm_model=model, llm_base_url=base_url,
                              llm_api_key=api_key or "not-needed")
    entries = annotate_book(book, config)
    if review and entries:
        entries = review_script(entries, config)
    return entries


def save_script(project: Path, entries) -> None:
    from ..annotate import save_script as _save

    _save(entries, project / "annotated_script.json")


def load_script(project: Path):
    from ..annotate import load_script as _load

    return _load(project / "annotated_script.json")


def speakers(entries) -> list[tuple[str, int]]:
    counts = Counter(e.speaker for e in entries)
    order = [NARRATOR] + [s for s, _ in counts.most_common() if s != NARRATOR]
    return [(s, counts[s]) for s in order if s in counts]


def default_cast(entries, narrator_voice: str, engine: str) -> list[list]:
    """[speaker, lines, voice] rows: narrator gets the chosen voice, characters cycle through the rest."""
    rows = []
    if engine == "kokoro":
        from ..synthesize.backends.kokoro import VOICES

        pool = [v for v in VOICES if v != narrator_voice]
        females = [v for v in pool if v[1] == "f"]
        males = [v for v in pool if v[1] == "m"]
        pool = [v for pair in zip(females, males) for v in pair]
    else:
        pool = []
    k = 0
    for spk, n in speakers(entries):
        if spk == NARRATOR:
            voice = narrator_voice
        else:
            voice = pool[k % len(pool)] if pool else narrator_voice
            k += 1
        rows.append([spk, n, voice])
    return rows


_ENGINE_CACHE: dict = {}


def get_engine(name: str):
    from ..synthesize import get_engine as _get

    if name not in _ENGINE_CACHE:
        _ENGINE_CACHE.clear()          # keep one model in GPU memory at a time
        _ENGINE_CACHE[name] = _get(name)
    return _ENGINE_CACHE[name]


def voice_config(speaker: str, voice: str):
    from ..synthesize.engine import VoiceConfig

    return VoiceConfig(speaker_id=speaker, ref_audio=voice or None)


def preview(engine_name: str, voice: str, speed: float, text: str | None = None) -> tuple[int, object]:
    engine = get_engine(engine_name)
    text = text or "It was a bright cold day in April, and the clocks were striking thirteen."
    audio = engine.synthesize(text, voice_config("PREVIEW", voice), speed=speed)
    return engine.sample_rate, audio


def make_audiobook(project: Path, entries, cast: dict[str, str], engine_name: str, speed: float,
                   fmt: str = "m4b", log=print) -> Path:
    """Synthesize every line, assemble chapters, export. `cast` maps speaker -> voice."""
    from ..assemble import assemble_chapters, export_m4b, export_mp3
    from ..synthesize import SynthesisConfig, synthesize_script

    book = json.loads((project / "parsed_book.json").read_text())
    titles = {c["index"]: c.get("title") for c in book["chapters"]}
    voice_map = {spk: voice_config(spk, v) for spk, v in cast.items()}
    voice_map.setdefault(NARRATOR, voice_config(NARRATOR, next(iter(cast.values()), None)))

    log(f"Loading the {engine_name} voices...")
    engine = get_engine(engine_name)
    audio_dir = project / "audio"
    shutil.rmtree(audio_dir, ignore_errors=True)
    step = max(1, len(entries) // 40)

    def progress(done, total):
        if done % step == 0 or done == total:
            log(f"Voicing lines: {done:,} / {total:,} ({100 * done // total}%)")

    rendered = synthesize_script(entries, voice_map, audio_dir,
                                 SynthesisConfig(engine_name=engine_name, speed=speed),
                                 engine=engine, progress=progress)
    log("Stitching chapters together...")
    chapters = assemble_chapters(rendered, project / "chapters", sample_rate=engine.sample_rate,
                                 chapter_titles=titles)
    safe = "".join(c if c.isalnum() or c in " -_" else "_" for c in book["title"]).strip() or "audiobook"
    out = project / f"{safe}.{fmt}"
    log(f"Exporting {fmt.upper()}...")
    if fmt == "mp3":
        export_mp3(chapters, out, title=book["title"], author=book["author"])
    else:
        export_m4b(chapters, out, title=book["title"], author=book["author"], sample_rate=engine.sample_rate)
    minutes = sum(c.duration for c in chapters) / 60
    log(f"Done: {out.name} ({minutes:.1f} min, {len(chapters)} chapters)")
    return out
