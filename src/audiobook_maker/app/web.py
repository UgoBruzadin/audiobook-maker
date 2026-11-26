"""Gradio UI: three steps (book, voices, make) on one page.

Run:  audiobook-maker-app            (or: python -m audiobook_maker.app.web)
Env:  DATA_DIR (projects + downloads), HOST/PORT, ANTHROPIC_API_KEY or LLM_BASE_URL/LLM_MODEL/LLM_API_KEY
"""

from __future__ import annotations

import os
import queue
import threading
import traceback
from pathlib import Path

import gradio as gr

from . import core

FULL_CAST = "Full cast (AI assigns each line to a character)"
SINGLE = "Single narrator"
PROVIDERS = {"Anthropic (Claude)": "anthropic", "OpenAI-compatible server": "openai"}


def _voice_choices(engine: str):
    if engine == "kokoro":
        from ..synthesize.backends.kokoro import VOICES

        return [(f"{label}", vid) for vid, label in VOICES.items()]
    return []


def _default_voice(engine: str) -> str:
    return "af_heart" if engine == "kokoro" else ""


# ---------- step 1: the book ----------

def on_upload(file):
    if file is None:
        return {}, gr.update(choices=[], value=[]), "", gr.update(interactive=False)
    project, book = core.new_project(file if isinstance(file, str) else file.name)
    labels = [core.chapter_label(c) for c in book["chapters"]]
    words = sum(len(p["text"].split()) for c in book["chapters"] for p in c["paragraphs"])
    info = (f"### {book['title']}\n{book['author']} · {len(labels)} chapters · {words:,} words · "
            f"about {words / 9300:.1f} hours of audio")
    state = {"project": str(project)}
    return state, gr.update(choices=labels, value=labels), info, gr.update(interactive=True)


# ---------- step 2: voices ----------

def on_engine(engine):
    choices = _voice_choices(engine)
    if choices:
        return gr.update(choices=choices, value=_default_voice(engine), allow_custom_value=False,
                         info="Preset voice")
    hint = ("XTTS: a built-in speaker name (e.g. 'Daisy Studious') or the path to a reference WAV "
            "you have the rights to") if engine == "xtts_v2" else "Path to a reference WAV you have the rights to"
    return gr.update(choices=[], value="", allow_custom_value=True, info=hint)


def on_mode(mode):
    full = mode == FULL_CAST
    return gr.update(visible=full), gr.update(visible=full)


def on_preview(engine, voice, speed):
    try:
        sr, audio = core.preview(engine, voice, speed)
        return (sr, audio)
    except Exception as e:
        raise gr.Error(f"Preview failed: {e}")


def _run_in_thread(fn):
    """Run fn(log) in a thread; yield the growing log until it finishes. Returns via the last yield."""
    q: queue.Queue = queue.Queue()
    out = {}

    def work():
        try:
            out["result"] = fn(lambda m: q.put(str(m)))
        except Exception as e:
            out["error"] = e
            q.put("ERROR: " + "".join(traceback.format_exception_only(type(e), e)).strip())
        finally:
            q.put(None)

    threading.Thread(target=work, daemon=True).start()
    lines = []
    while True:
        msg = q.get()
        if msg is None:
            break
        lines.append(msg)
        yield "\n".join(lines[-200:]), out
    yield "\n".join(lines[-200:]), out


def on_find_characters(state, chapters, provider_label, model, base_url, api_key, engine, narrator_voice):
    if not state.get("project"):
        raise gr.Error("Upload a book first.")
    project = Path(state["project"])
    book = core.select_chapters(core.json.loads((project / "parsed_book.json").read_text()), chapters)
    if not book["chapters"]:
        raise gr.Error("Pick at least one chapter.")
    provider = PROVIDERS[provider_label]

    def job(log):
        log(f"Reading {len(book['chapters'])} chapters with {model}... (this takes a while for long books)")
        entries = core.cast_script(book, provider, model, base_url, api_key)
        if not entries:
            raise RuntimeError("The model returned no lines. Check the provider, model and key.")
        core.save_script(project, entries)
        log(f"Found {len(core.speakers(entries)) - 1} characters in {len(entries):,} lines.")
        return entries

    for text, out in _run_in_thread(job):
        yield text, gr.update(), state
    if "result" in out:
        rows = core.default_cast(out["result"], narrator_voice, engine)
        state = {**state, "cast_ready": True}
        yield text, gr.update(value=rows, visible=True), state


# ---------- step 3: make it ----------

def on_make(state, chapters, mode, engine, narrator_voice, cast_rows, speed, fmt):
    if not state.get("project"):
        raise gr.Error("Upload a book first.")
    project = Path(state["project"])
    book = core.select_chapters(core.json.loads((project / "parsed_book.json").read_text()), chapters)
    if not book["chapters"]:
        raise gr.Error("Pick at least one chapter.")

    if mode == FULL_CAST:
        if not state.get("cast_ready"):
            raise gr.Error("Click 'Find characters' first (or switch to Single narrator).")
        keep = {c["index"] for c in book["chapters"]}
        entries = [e for e in core.load_script(project) if e.chapter_index in keep]
        rows = cast_rows.values.tolist() if hasattr(cast_rows, "values") else (cast_rows or [])
        cast = {str(r[0]): str(r[2]) for r in rows if r and r[0]}
    else:
        entries = core.narrator_script(book)
        cast = {core.NARRATOR: narrator_voice}
    if not entries:
        raise gr.Error("Nothing to read in the chosen chapters.")

    def job(log):
        log(f"{len(entries):,} lines to voice.")
        return core.make_audiobook(project, entries, cast, engine, speed, fmt, log=log)

    for text, out in _run_in_thread(job):
        yield text, gr.update(), gr.update()
    if "result" in out:
        path = str(out["result"])
        yield text, gr.update(value=path, visible=True), gr.update(value=path, visible=True)


# ---------- layout ----------

def build() -> gr.Blocks:
    engines = core.available_engines() or ["kokoro"]
    engine0 = "kokoro" if "kokoro" in engines else engines[0]
    with gr.Blocks(title="Audiobook Maker", theme=gr.themes.Soft(), css="footer{display:none}") as demo:
        state = gr.State({})
        gr.Markdown("# 📚 Audiobook Maker\nTurn an EPUB you own into a chaptered audiobook, on your own machine.")

        with gr.Group():
            gr.Markdown("### 1 · Book")
            with gr.Row():
                epub = gr.File(label="EPUB file", file_types=[".epub"], scale=1)
                info = gr.Markdown()
            chapters = gr.CheckboxGroup(label="Chapters to include", choices=[])

        with gr.Group():
            gr.Markdown("### 2 · Voices")
            with gr.Row():
                mode = gr.Radio([SINGLE, FULL_CAST], value=SINGLE, label="Cast", scale=2)
                engine = gr.Dropdown(engines, value=engine0, label="Voice engine", scale=1)
            with gr.Row():
                narrator = gr.Dropdown(_voice_choices(engine0), value=_default_voice(engine0),
                                       label="Narrator voice", scale=2)
                speed = gr.Slider(0.7, 1.4, value=1.0, step=0.05, label="Speed", scale=1)
            with gr.Row():
                preview_btn = gr.Button("▶ Preview voice", size="sm")
                preview_audio = gr.Audio(label="Preview", autoplay=True, interactive=False)

            with gr.Accordion("Full cast settings", open=True, visible=False) as llm_box:
                with gr.Row():
                    provider = gr.Dropdown(list(PROVIDERS), value="Anthropic (Claude)", label="AI provider")
                    model = gr.Textbox(value=os.environ.get("LLM_MODEL", "claude-opus-5-5"), label="Model")
                with gr.Row():
                    base_url = gr.Textbox(value=os.environ.get("LLM_BASE_URL", "http://localhost:8000/v1"),
                                          label="Server URL (OpenAI-compatible only)")
                    api_key = gr.Textbox(value="", type="password", label="API key",
                                         placeholder="Uses ANTHROPIC_API_KEY / LLM_API_KEY if empty")
                find_btn = gr.Button("🔎 Find characters")
            cast = gr.Dataframe(value=[["NARRATOR", 0, ""]], headers=["Speaker", "Lines", "Voice"],
                                datatype=["str", "number", "str"],
                                interactive=True, visible=False, label="Cast (edit the Voice column)")

        with gr.Group():
            gr.Markdown("### 3 · Make it")
            with gr.Row():
                fmt = gr.Radio(["m4b", "mp3"], value="m4b", label="Format (M4B keeps chapters)", scale=1)
                make_btn = gr.Button("🎧 Make audiobook", variant="primary", interactive=False, scale=2)
            log = gr.Textbox(label="Progress", lines=8, max_lines=14, autoscroll=True)
            with gr.Row():
                player = gr.Audio(label="Listen", visible=False, interactive=False)
                download = gr.File(label="Download", visible=False)

        gr.Markdown("<small>Only use books and reference voices you have the rights to. "
                    "Kokoro voices are Apache-2.0; XTTS v2 is for non-commercial use only.</small>")

        epub.change(on_upload, epub, [state, chapters, info, make_btn])
        engine.change(on_engine, engine, narrator)
        mode.change(on_mode, mode, [llm_box, cast])
        preview_btn.click(on_preview, [engine, narrator, speed], preview_audio)
        find_btn.click(on_find_characters,
                       [state, chapters, provider, model, base_url, api_key, engine, narrator],
                       [log, cast, state])
        make_btn.click(on_make, [state, chapters, mode, engine, narrator, cast, speed, fmt],
                       [log, player, download])
    return demo


def main():
    if os.environ.get("LLM_API_KEY") and not os.environ.get("ANTHROPIC_API_KEY"):
        os.environ.setdefault("OPENAI_API_KEY", os.environ["LLM_API_KEY"])
    demo = build()
    demo.queue(default_concurrency_limit=1).launch(
        server_name=os.environ.get("HOST", "0.0.0.0"),
        server_port=int(os.environ.get("PORT", "7860")),
        allowed_paths=[str(core.DATA_DIR)],
        show_error=True,
    )


if __name__ == "__main__":
    main()
