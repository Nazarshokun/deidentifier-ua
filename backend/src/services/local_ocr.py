"""On-device OCR for scanned PDFs: no server, no model download, no network.

Two backends, picked per platform (`LOCAL_OCR_BACKEND=auto`):

* ``vision`` — Apple's Live Text / Vision frameworks (macOS 13+), via ``ocrmac``. Ships with
  the OS, reads Ukrainian print and most handwriting well, ~0.5 s per page.
* ``tesseract`` — Tesseract via ``tesserocr`` (the wheels bundle the library;
  only the ``*.traineddata`` language files are needed, from
  ``TESSERACT_DATA_PATH``) or, when ``tesserocr`` is missing, the
  ``tesseract`` command-line tool. ~1–2 s per page.

Output has the same shape as the vision-LLM service — per page, lines with
0–1000-normalized boxes — so extraction, layout and the scanned-PDF rebuild
treat both the same. Same fail-closed rule as well: a page with ink that
yields no text fails the whole document instead of being dropped.
"""

import asyncio
import csv
import io
import os
import shutil
import subprocess
import sys
import tempfile

from ..core.config import Settings
from .ocr_dialects import TranscribedLine
from .vision_llm_ocr import _page_has_ink

# Gap between two text pieces on one row, as a share of the page width, above
# which they are separate lines (two table columns rather than a label and its
# value). Keeps "ПІБ: Сидоренко …" together and the neighbouring column apart.
_COLUMN_GAP = 0.04
# Vertical tolerance for "same row", as a share of the piece height.
_ROW_TOLERANCE = 0.5


# Below this many characters on an inked page, Tesseract's result is distrusted.
_MIN_TEXT_PER_PAGE = 150


class LocalOCRError(Exception):
    def __init__(self, message: str, status_code: int = 502):
        super().__init__(message)
        self.status_code = status_code


def available_backend(settings: Settings) -> str | None:
    """The backend that will run, or None when none is usable here."""
    wanted = settings.LOCAL_OCR_BACKEND
    if wanted in ("auto", "vision") and sys.platform == "darwin" and _vision_importable():
        return "vision"
    if wanted in ("auto", "tesseract") and (
        _tesserocr_importable() or shutil.which(settings.TESSERACT_CMD or "tesseract")
    ):
        return "tesseract"
    return None


def _vision_importable() -> bool:
    try:
        import ocrmac  # noqa: F401
    except Exception:
        return False
    return True


def _tesserocr_importable() -> bool:
    try:
        import tesserocr  # noqa: F401
    except Exception:
        return False
    return True


class LocalOCRService:
    def __init__(self, settings: Settings):
        backend = available_backend(settings)
        if backend is None:
            raise LocalOCRError(
                "No on-device OCR is available (Apple Vision on macOS, or Tesseract).",
                status_code=503,
            )
        self._settings = settings
        self._backend = backend

    @property
    def backend(self) -> str:
        return self._backend

    async def process_pdf(self, data: bytes, progress=None) -> list[list[TranscribedLine]]:
        return await asyncio.to_thread(self._process_sync, data, progress)

    def _process_sync(self, data: bytes, progress) -> list[list[TranscribedLine]]:
        import pypdfium2 as pdfium

        try:
            document = pdfium.PdfDocument(data)
        except Exception as exc:
            raise LocalOCRError(
                "The PDF could not be rendered for OCR (malformed?).", status_code=415
            ) from exc
        try:
            total = len(document)
            if total == 0:
                raise LocalOCRError("The PDF contains no pages.", status_code=422)
            if progress:
                progress("ocr", 0, total)
            pages: list[list[TranscribedLine]] = []
            for number, page in enumerate(document, start=1):
                image = page.render(scale=self._settings.LOCAL_OCR_RENDER_SCALE).to_pil()
                page.close()
                image = image.convert("RGB")
                lines = self._recognize(image)
                if not any(line.text.strip() for line in lines) and _page_has_ink(image):
                    raise LocalOCRError(
                        f"OCR produced no text for page {number}, which is not blank. "
                        "The document was not processed to avoid silently dropping a page.",
                        status_code=422,
                    )
                pages.append(lines)
                if progress:
                    progress("ocr", number, total)
            return pages
        finally:
            document.close()

    def _recognize(self, image) -> list[TranscribedLine]:
        if self._backend == "vision":
            return _rows_to_lines(_vision_pieces(image, self._settings))
        lines = _tesseract_lines(image, self._settings)
        # Tesseract reads dark, low-contrast or uneven scans poorly — sometimes
        # not at all. Such a page (little text, clearly inked) is read again
        # with RapidOCR's neural Cyrillic model, when it is installed.
        if sum(len(line.text) for line in lines) < _MIN_TEXT_PER_PAGE and _page_has_ink(image):
            rapid = _rapidocr_lines(image)
            if sum(len(line.text) for line in rapid) > sum(len(line.text) for line in lines):
                return rapid
        return lines


# --- Apple Vision --------------------------------------------------------------


_POOL = None


def _ocr_pool():
    """One helper process for Apple's OCR. Live Text only returns text on a
    process's MAIN thread (from the server's worker threads it silently
    yields nothing), so it runs in a spawned process whose main thread is
    free. Started on first use and reused; it holds no document between pages."""
    global _POOL
    if _POOL is None:
        import atexit
        import multiprocessing
        from concurrent.futures import ProcessPoolExecutor

        _POOL = ProcessPoolExecutor(max_workers=1, mp_context=multiprocessing.get_context("spawn"))
        atexit.register(_POOL.shutdown, wait=False, cancel_futures=True)
    return _POOL


def _vision_pieces(image, settings: Settings) -> list[tuple[float, float, float, float, str]]:
    languages = ["uk-UA", "en-US"] if settings.DOCUMENT_LANGUAGE == "uk" else ["de-DE", "en-US"]
    buffer = io.BytesIO()
    image.save(buffer, format="PNG")
    return _ocr_pool().submit(apple_ocr_png, buffer.getvalue(), languages).result(timeout=300)


def apple_ocr_png(png: bytes, languages: list[str]) -> list[tuple[float, float, float, float, str]]:
    """Runs in the helper process: Live Text first, plain Vision as fallback.

    Live Text (VisionKit, macOS 13+) reads markedly more of a dense scan than
    the plain Vision request — on a pathology report it kept table rows and
    paragraph tails that Vision silently dropped."""
    from ocrmac import ocrmac
    from PIL import Image

    image = Image.open(io.BytesIO(png)).convert("RGB")
    results = []
    try:
        results = ocrmac.OCR(image, language_preference=languages, framework="livetext").recognize()
    except Exception:
        results = []
    if not results:
        results = ocrmac.OCR(
            image, language_preference=languages, recognition_level="accurate"
        ).recognize()
    pieces = []
    for text, _confidence, (x, y, w, h) in results:
        # Boxes are normalized with the origin bottom-left.
        pieces.append((x, 1 - y - h, x + w, 1 - y, text))
    return pieces


def _rows_to_lines(pieces: list[tuple[float, float, float, float, str]]) -> list[TranscribedLine]:
    """Group recognized pieces into rows (reading order), then split a row at
    wide gaps so table columns stay separate lines with their own boxes."""
    rows: list[list[tuple[float, float, float, float, str]]] = []
    for piece in sorted(pieces, key=lambda p: (p[1], p[0])):
        x1, y1, x2, y2, _ = piece
        height = max(y2 - y1, 1e-6)
        if rows:
            last = rows[-1]
            centre = (y1 + y2) / 2
            last_centre = sum((p[1] + p[3]) / 2 for p in last) / len(last)
            if abs(centre - last_centre) <= height * _ROW_TOLERANCE:
                last.append(piece)
                continue
        rows.append([piece])

    lines: list[TranscribedLine] = []
    for row in rows:
        row.sort(key=lambda p: p[0])
        segment = [row[0]]
        for piece in row[1:]:
            if piece[0] - segment[-1][2] > _COLUMN_GAP:
                lines.append(_segment_line(segment))
                segment = [piece]
            else:
                segment.append(piece)
        lines.append(_segment_line(segment))
    return lines


def _norm_box(x1: float, y1: float, x2: float, y2: float) -> tuple[int, int, int, int]:
    return tuple(max(0, min(1000, round(v * 1000))) for v in (x1, y1, x2, y2))


def _segment_line(segment) -> TranscribedLine:
    words: list[str] = []
    parts: list[tuple[int, int, int, int, int, int]] = []
    position = 0
    for x1, y1, x2, y2, text in segment:
        text = text.strip()
        if not text:
            continue
        if words:
            position += 1  # the joining space
        parts.append((position, position + len(text), *_norm_box(x1, y1, x2, y2)))
        words.append(text)
        position += len(text)
    box = _norm_box(
        min(p[0] for p in segment),
        min(p[1] for p in segment),
        max(p[2] for p in segment),
        max(p[3] for p in segment),
    )
    return TranscribedLine(" ".join(words), box, parts)


# --- RapidOCR (fallback for pages Tesseract cannot read) ------------------------

_RAPID = None


def _rapid_engine():
    global _RAPID
    if _RAPID is None:
        from rapidocr import LangRec, ModelType, OCRVersion, RapidOCR

        _RAPID = RapidOCR(
            params={
                "Rec.lang_type": LangRec.CYRILLIC,
                "Rec.ocr_version": OCRVersion.PPOCRV5,
                "Rec.model_type": ModelType.MOBILE,
            }
        )
    return _RAPID


def _rapidocr_lines(image) -> list[TranscribedLine]:
    try:
        engine = _rapid_engine()
    except Exception:  # noqa: BLE001 — not installed: keep Tesseract's result
        return []
    result = engine(image)
    if not result.txts:
        return []
    width, height = image.size
    pieces = []
    for box, text in zip(result.boxes, result.txts, strict=False):
        xs = [point[0] for point in box]
        ys = [point[1] for point in box]
        pieces.append((min(xs) / width, min(ys) / height, max(xs) / width, max(ys) / height, text))
    return _rows_to_lines(pieces)


# --- Tesseract -----------------------------------------------------------------


def _tesseract_languages(settings: Settings) -> str:
    return "+".join(settings.ocr_languages)


def _tessdata_path(settings: Settings) -> str | None:
    return settings.TESSERACT_DATA_PATH or os.environ.get("TESSDATA_PREFIX") or None


def _tesseract_lines(image, settings: Settings) -> list[TranscribedLine]:
    if _tesserocr_importable():
        return _tesserocr_lines(image, settings)
    return _tesseract_cli_lines(image, settings)


def _tesserocr_lines(image, settings: Settings) -> list[TranscribedLine]:
    import tesserocr

    kwargs = {"lang": _tesseract_languages(settings)}
    path = _tessdata_path(settings)
    if path:
        kwargs["path"] = path
    with tesserocr.PyTessBaseAPI(**kwargs) as api:
        api.SetImage(image)
        api.Recognize()
        tsv = api.GetTSVText(0)
    header = "\t".join(_TSV_COLUMNS) + "\n"
    return _tsv_lines(header + tsv, *image.size)


_TSV_COLUMNS = (
    "level page_num block_num par_num line_num word_num left top width height conf text".split()
)


def _tesseract_cli_lines(image, settings: Settings) -> list[TranscribedLine]:
    """The command-line tool's TSV output, grouped into its own text lines.
    The page image goes through a private temporary file that is deleted at
    once; nothing else touches the disk."""
    command = settings.TESSERACT_CMD or "tesseract"
    width, height = image.size
    with tempfile.TemporaryDirectory() as tmp:
        path = os.path.join(tmp, "page.png")
        image.save(path)
        args = [command, path, "stdout", "-l", _tesseract_languages(settings), "tsv"]
        tessdata = _tessdata_path(settings)
        if tessdata:
            args[1:1] = ["--tessdata-dir", tessdata]
        try:
            result = subprocess.run(args, capture_output=True, check=True, timeout=300)
        except (OSError, subprocess.SubprocessError) as exc:
            raise LocalOCRError("Tesseract OCR failed.", status_code=502) from exc
    return _tsv_lines(result.stdout.decode("utf-8"), width, height)


def _tsv_lines(tsv: str, width: int, height: int) -> list[TranscribedLine]:
    """Tesseract's TSV (word level 5) grouped into its text lines, keeping
    every word's box."""
    reader = csv.DictReader(io.StringIO(tsv), delimiter="\t")
    groups: dict[tuple[str, str, str, str], list[dict]] = {}
    for row in reader:
        if row.get("level") != "5" or not (row.get("text") or "").strip():
            continue
        key = (row["page_num"], row["block_num"], row["par_num"], row["line_num"])
        groups.setdefault(key, []).append(row)
    lines: list[TranscribedLine] = []
    for words in groups.values():
        segment = [
            (
                int(w["left"]) / width,
                int(w["top"]) / height,
                (int(w["left"]) + int(w["width"])) / width,
                (int(w["top"]) + int(w["height"])) / height,
                w["text"],
            )
            for w in words
        ]
        lines.append(_segment_line(segment))
    return lines  # Tesseract's block order is already the reading order
