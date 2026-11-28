"""Gemma audit: find what the rules may have missed, for a person to confirm.

Runs on THIS computer only. For every PDF in a folder (recursively):

1. the app's own pipeline (on-device OCR + rules, names-only policy) — exactly
   what colleagues get;
2. Gemma (via llama.cpp's `llama-server`, started and stopped here) as an
   independent second reader of the same OCR text;
3. disagreements become review cards:
   * "missed?"  — a name Gemma found that the rules did not mask;
   * "check"    — a rule finding of the uncertain kinds (fuzzy spelling,
                  neighbouring word), which may be over-masking.

Output folder (keep it on this computer — it contains patient data):
    review.html   cards with a crop of the scan, ✓ / ✗ buttons; "Export"
                  saves confirmed PATTERNS with every name replaced by <NAME>
    summary.json  per-file numbers (no names): pages, times, counts
    documents.jsonl  OCR text + detected name spans per file — the raw
                  material for training a small model (tools/audit/build_training.py)

Usage (from the repository root):
    uv run python -m tools.audit.audit --input "<folder with PDFs>" \\
        --output "<output folder>" --model <path to gemma .gguf>
"""

import argparse
import asyncio
import base64
import html
import io
import json
import os
import shutil
import socket
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

# Same configuration as the desktop app (desktop/launcher.py).
os.environ.setdefault("ENV_PATH", str(ROOT / "no-env-file"))
os.environ.setdefault("DETECTORS", "rules")
os.environ.setdefault("OCR_ENGINE", "local")
os.environ.setdefault("APP_INPUT_FORMATS", "pdf")
os.environ.setdefault("DOCUMENT_LANGUAGE", "uk")
os.environ.setdefault("LLM_RECHECK_ENABLED", "false")

UNCERTAIN_GROUNDINGS = {"fuzzy_name", "propagated_name_part", "patronymic_tail"}
CONTEXT = 70


# --- llama-server ----------------------------------------------------------------


def _free_port() -> int:
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        return sock.getsockname()[1]


def start_model(model: Path, server: str):
    port = _free_port()
    process = subprocess.Popen(
        [
            server,
            "--model",
            str(model),
            "--host",
            "127.0.0.1",
            "--port",
            str(port),
            "--ctx-size",
            "8192",
            "--n-gpu-layers",
            "999",
            "--alias",
            "audit-model",
            "--jinja",
            "--chat-template-kwargs",
            '{"enable_thinking": false}',
            "--no-webui",
        ],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    for _ in range(600):
        if process.poll() is not None:
            raise SystemExit("llama-server exited while loading the model")
        try:
            with urllib.request.urlopen(f"http://127.0.0.1:{port}/health", timeout=2) as reply:
                if reply.status == 200:
                    return process, port
        except OSError:
            pass
        time.sleep(0.5)
    process.terminate()
    raise SystemExit("the model did not become ready")


# --- one document --------------------------------------------------------------------


async def audit_file(path: Path, settings, llm_settings, render_scale: float):
    from backend.src.utils.extraction import extract_document
    from backend.src.utils.llm_detection import LLMDetector
    from backend.src.utils.pipeline import run_anonymization

    data = path.read_bytes()
    started = time.time()
    doc = await extract_document(data, "document.pdf", settings)
    result = await run_anonymization(
        doc.text,
        settings,
        source_type=doc.source_type,
        output_language="uk",
        layout=doc.layout,
        page_count=len(doc.pages),
    )
    app_seconds = time.time() - started

    started = time.time()
    if llm_settings is None:
        from backend.src.utils.detector_base import DetectionOutcome

        outcome = DetectionOutcome(spans=[])
    else:
        outcome = await LLMDetector(llm_settings).detect(doc.text)
    model_seconds = time.time() - started

    masked = [e for e in result.entities if e.status != "PRESERVED"]
    names = [e for e in masked if e.entity_type == "PERSON_NAME"]

    def covered(start, end):
        return any(e.start < end and start < e.end for e in masked)

    cards = []
    seen = set()
    for span in outcome.spans:
        if span.entity_type != "PERSON_NAME" or covered(span.start, span.end):
            continue
        key = (span.start, span.end)
        if key in seen:
            continue
        seen.add(key)
        cards.append({"kind": "missed", "start": span.start, "end": span.end})
    for entity in names:
        if entity.metadata.get("grounding") in UNCERTAIN_GROUNDINGS:
            cards.append(
                {
                    "kind": "check",
                    "start": entity.start,
                    "end": entity.end,
                    "how": entity.metadata.get("grounding"),
                }
            )

    # One card per distinct word: the model flags "пацієнта" on every page.
    unique: dict[tuple[str, str], dict] = {}
    for card in cards:
        key = (card["kind"], doc.text[card["start"] : card["end"]].casefold())
        if key in unique:
            unique[key]["count"] += 1
        else:
            unique[key] = card | {"count": 1}
    cards = list(unique.values())

    images = _render_pages(data, render_scale) if cards else {}
    for card in cards:
        card.update(_card_view(doc, names, card, images))
    document_record = {
        "file": path.name,
        "text": doc.text,
        "rule_names": [[e.start, e.end] for e in names],
        "candidates": [[c["start"], c["end"], c["kind"]] for c in cards],
    }
    return {
        "document": document_record,
        "file": path.name,
        "pages": len(doc.pages) or 1,
        "app_seconds": round(app_seconds, 1),
        "model_seconds": round(model_seconds, 1),
        "rule_names": len(names),
        "model_names": len([s for s in outcome.spans if s.entity_type == "PERSON_NAME"]),
        "cards": cards,
    }


def _render_pages(data: bytes, scale: float):
    import pypdfium2 as pdfium

    document = pdfium.PdfDocument(data)
    try:
        return {
            i + 1: page.render(scale=scale).to_pil().convert("RGB")
            for i, page in enumerate(document)
        }
    finally:
        document.close()


def _card_view(doc, names, card, images):
    text = doc.text
    start, end = card["start"], card["end"]
    before = text[max(0, start - CONTEXT) : start]
    after = text[end : end + CONTEXT]
    line = next((ln for ln in doc.layout if ln.start <= start < ln.end and ln.measured), None)
    crop = ""
    if line and line.page_number in images:
        image = images[line.page_number]
        width, height = image.size
        pad_y = (line.y2 - line.y1) * 2.5
        box = (
            0,
            max(0, int((line.y1 - pad_y) / 1000 * height)),
            width,
            min(height, int((line.y2 + pad_y) / 1000 * height)),
        )
        piece = image.crop(box)
        piece.thumbnail((1100, 400))
        buffer = io.BytesIO()
        piece.save(buffer, format="JPEG", quality=80)
        crop = base64.b64encode(buffer.getvalue()).decode()

    # The exportable PATTERN: context with this candidate and every other
    # detected name replaced, so no name ever leaves this computer.
    def mask(fragment: str, offset: int) -> str:
        chars = list(fragment)
        for entity in names:
            for i in range(max(entity.start, offset), min(entity.end, offset + len(fragment))):
                chars[i - offset] = "\0"
        out, previous = [], False
        for char in chars:
            if char == "\0":
                if not previous:
                    out.append("<NAME>")
                previous = True
            else:
                out.append(char)
                previous = False
        return "".join(out)

    return {
        "page": line.page_number if line else None,
        "text": text[start:end],
        "before": before,
        "after": after,
        "pattern": {
            "before": mask(before, start - len(before)),
            "candidate_shape": _shape(text[start:end]),
            "after": mask(after, end),
        },
        "crop": crop,
    }


def _shape(value: str) -> str:
    """Letter classes only: "Олешандр" → "Ullllll" (U upper, l lower, d digit)."""
    out = []
    for char in value:
        if char.isupper():
            out.append("U")
        elif char.islower():
            out.append("l")
        elif char.isdigit():
            out.append("d")
        else:
            out.append(char)
    return "".join(out)


# --- report --------------------------------------------------------------------------


def write_review(output: Path, results: list[dict]) -> None:
    cards_html = []
    for f_index, result in enumerate(results):
        for c_index, card in enumerate(result["cards"]):
            card_id = f"{f_index}-{c_index}"
            label = (
                "Можливо пропущено (Gemma)" if card["kind"] == "missed" else "Перевірити (правило)"
            )
            pattern = html.escape(json.dumps(card["pattern"], ensure_ascii=False))
            image = (
                f'<img src="data:image/jpeg;base64,{card["crop"]}" alt="crop">'
                if card["crop"]
                else ""
            )
            cards_html.append(
                f"""<article class="card {card["kind"]}" data-id="{card_id}" data-kind="{card["kind"]}" data-pattern="{pattern}">
  <header><b>{label}</b> · {html.escape(result["file"])} · стор. {card["page"] or "?"}</header>
  {image}
  <p class="ctx">…{html.escape(card["before"])}<mark>{html.escape(card["text"])}</mark>{html.escape(card["after"])}…</p>
  <div class="actions"><button data-v="name">✓ Це ім'я</button><button data-v="not">✗ Не ім'я</button></div>
</article>"""
            )
    files_rows = "".join(
        f"<tr><td>{html.escape(r['file'])}</td><td>{r['pages']}</td><td>{r['app_seconds']}</td>"
        f"<td>{r['model_seconds']}</td><td>{r['rule_names']}</td>"
        f"<td>{sum(c['kind'] == 'missed' for c in r['cards'])}</td></tr>"
        for r in results
    )
    page = REVIEW_TEMPLATE.replace("{{FILES}}", files_rows).replace(
        "{{CARDS}}", "\n".join(cards_html) or "<p>Розбіжностей немає.</p>"
    )
    (output / "review.html").write_text(page, encoding="utf-8")


REVIEW_TEMPLATE = """<!doctype html><html lang="uk"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Аудит анонімізації</title>
<style>
:root{--bg:#fff;--fg:#1a1a1a;--muted:#666;--card:#f6f6f4;--line:#ddd;--accent:#1f6feb;--ok:#1a7f37;--no:#b42318}
@media (prefers-color-scheme:dark){:root{--bg:#141414;--fg:#eee;--muted:#aaa;--card:#1f1f1f;--line:#333}}
body{background:var(--bg);color:var(--fg);font:15px/1.45 system-ui,sans-serif;margin:0 auto;max-width:1150px;padding:16px}
h1{font-size:20px}table{border-collapse:collapse;margin:8px 0 20px}td,th{border:1px solid var(--line);padding:4px 8px;text-align:left}
.card{background:var(--card);border:1px solid var(--line);border-radius:8px;padding:12px;margin:12px 0}
.card img{max-width:100%;border:1px solid var(--line);display:block;margin:8px 0}
.ctx{font-family:ui-monospace,monospace;font-size:13px;white-space:pre-wrap;color:var(--muted)}
mark{background:#ffd24d;color:#000}.actions button{font-size:15px;padding:6px 14px;margin-right:8px;cursor:pointer}
.card[data-v=name]{border-color:var(--ok);border-width:3px}.card[data-v=not]{border-color:var(--no);border-width:3px;opacity:.7}
#bar{position:sticky;top:0;background:var(--bg);padding:8px 0;border-bottom:1px solid var(--line)}
</style></head><body>
<h1>Аудит анонімізації — перевірка розбіжностей</h1>
<p>Файл містить дані пацієнтів: зберігайте його лише на цьому комп'ютері. «Експорт» зберігає тільки
<b>шаблони</b> (контекст, де кожне ім'я замінено на &lt;NAME&gt;), без імен і без зображень.</p>
<table><tr><th>Файл</th><th>Сторінок</th><th>Програма, с</th><th>Gemma, с</th><th>Імен (правила)</th><th>Можливо пропущено</th></tr>{{FILES}}</table>
<div id="bar"><span id="count"></span> <button id="export">Експорт підтверджених шаблонів</button></div>
{{CARDS}}
<script>
const KEY='deid-audit:'+location.pathname;
let state={};try{state=JSON.parse(localStorage.getItem(KEY)||'{}')}catch(e){}
function save(){try{localStorage.setItem(KEY,JSON.stringify(state))}catch(e){}}
function paint(){document.querySelectorAll('.card').forEach(c=>{const v=state[c.dataset.id];if(v)c.dataset.v=v;else delete c.dataset.v});
const all=document.querySelectorAll('.card').length;document.getElementById('count').textContent=`Перевірено ${Object.keys(state).length} з ${all}`}
document.querySelectorAll('.card button').forEach(b=>b.onclick=()=>{const c=b.closest('.card');state[c.dataset.id]=b.dataset.v;save();paint()});
document.getElementById('export').onclick=()=>{const out=[];document.querySelectorAll('.card').forEach(c=>{const v=state[c.dataset.id];
if(v)out.push({id:c.dataset.id,kind:c.dataset.kind,verdict:v,pattern:JSON.parse(c.dataset.pattern)})});
const blob=new Blob([JSON.stringify({version:1,cases:out},null,1)],{type:'application/json'});
const a=document.createElement('a');a.href=URL.createObjectURL(blob);a.download='confirmed_patterns.json';a.click()};
paint();
</script></body></html>"""


# --- main ----------------------------------------------------------------------------


async def run(args) -> None:
    from backend.src.core.config import Settings

    settings = Settings()
    server = args.server or shutil.which("llama-server")
    if args.model and not server:
        raise SystemExit("llama-server not found (brew install llama.cpp)")
    pdfs = sorted(p for p in Path(args.input).rglob("*.pdf"))
    if not pdfs:
        raise SystemExit("no PDFs found")
    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=True)

    process, port = start_model(Path(args.model), server) if args.model else (None, None)
    try:
        llm_settings = (
            None
            if not args.model
            else settings.model_copy(
                update={
                    "OPENAI_API_BASE": f"http://127.0.0.1:{port}/v1",
                    "OPENAI_API_KEY": "local",
                    "LLM_MODEL": "audit-model",
                    "LLM_CHUNK_CHARS": 6000,
                    "LLM_CHUNK_OVERLAP": 300,
                    "LLM_DETECTION_PASSES": 1,
                    "LLM_MAX_CONCURRENT_REQUESTS": 1,
                }
            )
        )
        results = []
        for index, pdf in enumerate(pdfs, 1):
            print(f"[{index}/{len(pdfs)}] {pdf.name}", flush=True)
            try:
                results.append(await audit_file(pdf, settings, llm_settings, args.scale))
            except Exception as exc:  # noqa: BLE001 — one bad file must not stop the batch
                print(f"   failed: {type(exc).__name__}", flush=True)
                results.append(
                    {
                        "file": pdf.name,
                        "pages": 0,
                        "app_seconds": 0,
                        "model_seconds": 0,
                        "rule_names": 0,
                        "model_names": 0,
                        "cards": [],
                        "error": type(exc).__name__,
                    }
                )
    finally:
        if process:
            process.terminate()

    with (output / "documents.jsonl").open("w", encoding="utf-8") as handle:
        for f_index, result in enumerate(results):
            record = result.pop("document", None)
            if record:
                record["cards"] = [
                    f"{f_index}-{c_index}" for c_index in range(len(result["cards"]))
                ]
                handle.write(json.dumps(record, ensure_ascii=False) + "\n")
    write_review(output, results)
    summary = [
        {k: v for k, v in r.items() if k != "cards"}
        | {
            "missed_candidates": sum(c["kind"] == "missed" for c in r["cards"]),
            "check_candidates": sum(c["kind"] == "check" for c in r["cards"]),
        }
        for r in results
    ]
    (output / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=1))
    total_missed = sum(s["missed_candidates"] for s in summary)
    total_pages = sum(s["pages"] for s in summary)
    print(
        f"done: {len(results)} files, {total_pages} pages, {total_missed} possible misses to review"
    )
    print(f"open: {output / 'review.html'}")


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--input", required=True, help="folder with PDFs (searched recursively)")
    parser.add_argument("--output", required=True, help="folder for review.html and summary.json")
    parser.add_argument("--model", help="Gemma .gguf file; omit to only extract text + rule labels")
    parser.add_argument("--server", help="llama-server executable (default: from PATH)")
    parser.add_argument("--scale", type=float, default=1.6, help="render scale of the crops")
    asyncio.run(run(parser.parse_args()))


if __name__ == "__main__":
    main()
