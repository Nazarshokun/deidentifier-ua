"""Ukrainian documents end to end: rules, grounding, PDF-only input, and a
Cyrillic PDF through detection, export and the scanned-PDF rebuild.

Runs with the shipped defaults (Ukrainian output, Ukrainian prompts, PDF only).
All documents are synthetic.
"""

import asyncio
import io
from pathlib import Path

import pytest

from backend.src.core.config import Settings, get_settings
from backend.src.schemas.entities import EntityType
from backend.src.utils.grounding import Mention, ground_mentions
from backend.src.utils.rules import RuleBasedDetector
from backend.src.utils.rules_uk import valid_rnokpp

pytestmark = pytest.mark.uk_defaults

FIXTURE = Path(__file__).parent.parent / "files" / "synthetic_discharge_uk.txt"


def _detect(text: str) -> dict[str, set[str]]:
    spans = asyncio.run(RuleBasedDetector().detect(text)).spans
    found: dict[str, set[str]] = {}
    for span in spans:
        found.setdefault(span.entity_type.value, set()).add(span.text)
    return found


def _cyrillic_pdf(lines: list[str]) -> bytes:
    """A native PDF with an embedded Unicode font (text layer in Cyrillic)."""
    from reportlab.pdfgen import canvas

    from backend.src.utils.pdf_export import _FONT, _register_fonts

    _register_fonts()
    buffer = io.BytesIO()
    pdf = canvas.Canvas(buffer)
    pdf.setFont(_FONT, 10)
    for index, line in enumerate(lines):
        pdf.drawString(40, 800 - index * 16, line)
    pdf.showPage()
    pdf.save()
    return buffer.getvalue()


def _pdf_text(data: bytes) -> str:
    from pypdf import PdfReader

    return "\n".join(page.extract_text() or "" for page in PdfReader(io.BytesIO(data)).pages)


# --- rules -------------------------------------------------------------------


def test_rules_cover_a_ukrainian_discharge_summary():
    found = _detect(FIXTURE.read_text(encoding="utf-8"))
    expected = {
        "PERSON_NAME": {
            "Петренко Іван Васильович",
            "Івана Васильовича",
            "Коваль О.М.",
            "Мельник Ольга Степанівна",
            "Д.В. Бондаренко",
        },
        "DATE_OF_BIRTH": {"14.03.1965"},
        "ID_NUMBER": {"3141592650", "КВ 123456", "4521/24", "4KX2-7HP1-9MM3-2AT6"},
        "PHONE": {"+380 44 123-45-67", "067 765 43 21"},
        "ADDRESS": {"м. Київ", "м. Лубни", "Полтавська обл.", "вул. Шевченка, 23, кв. 41"},
        "ORGANIZATION": {
            "КНП «Міська клінічна лікарня №7» Київської міської ради",
            "Хірургічне відділення № 2",
            "ТОВ «Агросвіт»",
            "ЦПМСД №3",
            "палаті № 12",
        },
        "AGE": {"59 років"},
        "OTHER_DATE": {"02.09.2024", "16 вересня 2024 р."},
        "EMAIL": {"hirurgia7@example.ua"},
    }
    for entity_type, texts in expected.items():
        missing = texts - found.get(entity_type, set())
        assert not missing, (entity_type, missing)


def test_rules_leave_clinical_prose_alone():
    prose = (
        "Призначено: Метформін 500 мг 2 рази на добу. Гемоглобін 128 г/л, лейкоцити 7,2. "
        "Рекомендовано контроль через 3 місяці. Протягом 5 років приймає аспірин. "
        "Діагноз: С18.7 Аденокарцинома сигмоподібної кишки, pT3N1M0."
    )
    assert _detect(prose) == {}


@pytest.mark.parametrize(
    ("text", "entity_type"),
    [
        ("Тел. (044) 234-56-78", "PHONE"),
        ("+380671234567", "PHONE"),
        ("УНЗР 19650314-01234", "ID_NUMBER"),
        ("ID-картка: 001234567", "ID_NUMBER"),
        ("Дата народження: «14» березня 1965 р.", "DATE_OF_BIRTH"),
        ("Петренко І.В., 1965 р.н.", "DATE_OF_BIRTH"),
        ("IBAN UA213223130000026007233566001", "ID_NUMBER"),
        ("смт Іванків, Вишгородський р-н", "ADDRESS"),
        ("просп. Перемоги, 37/2", "ADDRESS"),
        ("Обласна клінічна лікарня ім. І.І. Мечникова", "ORGANIZATION"),
        ("5-річна дитина", "AGE"),
    ],
)
def test_individual_ukrainian_identifiers(text, entity_type):
    assert entity_type in _detect(text), text


def test_rnokpp_checksum():
    assert valid_rnokpp("3141592650")
    assert not valid_rnokpp("3141592651")
    assert not valid_rnokpp("12345")
    # An unlabelled 10-digit number counts only when the checksum holds.
    assert "ID_NUMBER" not in _detect("Результат 3141592651 одиниць")
    assert "ID_NUMBER" in _detect("Код 3141592650 у реєстрі")


# --- grounding ---------------------------------------------------------------


def test_declined_names_and_homoglyphs_are_grounded():
    text = (
        "ПІБ: Петренко Іван Васильович. Пацієнта Петренка Івана оглянуто. "
        "Iвану Васильовичу рекомендовано контроль."  # Latin "I"
    )
    spans, warnings = ground_mentions(
        text, [Mention("Петренко Іван Васильович", EntityType.PERSON_NAME, "patient")]
    )
    texts = {span.text for span in spans}
    assert {"Петренка", "Івана", "Iвану", "Васильовичу"} <= texts
    assert not warnings
    # Every form of the one person shares one tag group → one [ОСОБА_n].
    assert len({span.metadata["tag_group"] for span in spans}) == 1


def test_apostrophe_variants_are_grounded():
    text = "Донька: Мар’яна Коваль."
    spans, warnings = ground_mentions(text, [Mention("Мар'яна Коваль", EntityType.PERSON_NAME)])
    assert any(span.text == "Мар’яна Коваль" for span in spans)
    assert not warnings


def test_short_names_are_not_inflected():
    # "Віра" (also "faith") has a three-letter stem: no declined matching.
    spans, _ = ground_mentions(
        "Віра Коваль. Віри у одужання.", [Mention("Віра", EntityType.PERSON_NAME)]
    )
    assert {span.text for span in spans} == {"Віра"}


# --- prompts and settings ----------------------------------------------------


def test_defaults_are_ukrainian_and_pdf_only():
    settings = Settings(APP_INPUT_FORMATS="pdf")
    assert settings.DOCUMENT_LANGUAGE == "uk"
    assert settings.input_formats == ["pdf"]
    assert settings.ocr_languages == ["ukr", "eng"]
    assert Settings.model_fields["APP_INPUT_FORMATS"].default == "pdf"

    from backend.src.utils.llm_detection import LLMDetector, _recheck_system_prompt
    from backend.src.utils.policy import DEFAULT_OUTPUT_LANGUAGE

    assert "Ukrainian clinical documents" in LLMDetector(settings)._system_prompt()
    assert "[ОСОБА_1]" in _recheck_system_prompt(DEFAULT_OUTPUT_LANGUAGE, "uk")


@pytest.fixture()
def pdf_only(monkeypatch):
    monkeypatch.setenv("APP_INPUT_FORMATS", "pdf")
    get_settings.cache_clear()


def test_non_pdf_uploads_are_refused_by_default(pdf_only, client):
    response = client.post(
        "/api/v1/anonymize", files={"file": ("brief.txt", b"text", "text/plain")}
    )
    assert response.status_code == 415
    assert client.get("/api/v1/status").json()["input_formats"] == ["pdf"]


# --- PDFs --------------------------------------------------------------------

_LETTER = [
    "КНП «Міська клінічна лікарня №7»",
    "ПІБ: Петренко Іван Васильович",
    "Дата народження: 14.03.1965",
    "Адреса: м. Лубни, вул. Шевченка, 23, кв. 41",
    "Тел.: +380 44 123-45-67",
    "Проведено лапароскопічну холецистектомію без ускладнень.",
    "Лікуючий лікар: Мельник Ольга Степанівна",
]


def test_ukrainian_native_pdf_is_anonymized_and_exported(pdf_only, client):
    pdf = _cyrillic_pdf(_LETTER)
    body = client.post(
        "/api/v1/anonymize", files={"file": ("vypyska.pdf", pdf, "application/pdf")}
    ).json()
    anonymized = body["anonymized_text"]
    assert body["source_type"] == "pdf"
    assert body["output_language"] == "uk"
    # Default policy: names only. Everything else is detected but kept.
    for secret in ("Петренко", "Мельник", "Ольга"):
        assert secret not in anonymized, secret
    assert "[ОСОБА_1]" in anonymized
    for kept in ("14.03.1965", "Шевченка", "123-45-67", "холецистектомію"):
        assert kept in anonymized, kept
    detected = {e["entity_type"] for e in body["entities"]}
    assert {"DATE_OF_BIRTH", "ADDRESS", "PHONE"} <= detected
    assert body["validation"]["status"] == "PASS", body["validation"]["warnings"]

    response = client.post(
        "/api/v1/export/pdf",
        files={"file": ("vypyska.pdf", pdf, "application/pdf")},
        data={"request_id": body["request_id"], "overrides": "[]"},
    )
    assert response.status_code == 200, response.text
    assert "anonimizovano.pdf" in response.headers["content-disposition"]
    exported = _pdf_text(response.content)
    for secret in ("Петренко", "Мельник"):
        assert secret not in exported, secret
    assert "Шевченка" in exported  # addresses are kept by default
    assert "холецистектомію" in exported  # clinical text stays selectable


def test_scanned_rebuild_typesets_cyrillic():
    from backend.src.schemas.entities import AppliedEntity, SpanStatus, TransformationType
    from backend.src.utils.layout import LayoutLine
    from backend.src.utils.pdf_export import rebuild_scanned_pdf

    source = "Пацієнт: Петренко Іван Васильович\nДіагноз: гострий холецистит."
    start = source.index("Петренко")
    name = "Петренко Іван Васильович"
    entity = AppliedEntity(
        start=start,
        end=start + len(name),
        text=name,
        entity_type=EntityType.PERSON_NAME,
        confidence=0.9,
        detector="rules",
        transformation=TransformationType.CONSISTENT_TAG,
        replacement="[ОСОБА_1]",
        status=SpanStatus.TAGGED,
    )
    first_end = source.index("\n")
    layout = [
        LayoutLine(page_number=1, x1=80, y1=100, x2=900, y2=130, start=0, end=first_end),
        LayoutLine(
            page_number=1, x1=80, y1=140, x2=900, y2=170, start=first_end + 1, end=len(source)
        ),
    ]
    output = rebuild_scanned_pdf(source, layout, [entity], page_count=1)
    extracted = _pdf_text(output)
    assert "Петренко" not in extracted
    assert "[ОСОБА_1]" in extracted
    assert "холецистит" in extracted  # Cyrillic survives — no "???" from latin-1
    assert "?" not in extracted


def test_declined_name_shares_the_tag_of_the_full_name():
    from backend.src.utils.transformation import apply_policy

    text = FIXTURE.read_text(encoding="utf-8")
    spans = asyncio.run(RuleBasedDetector().detect(text)).spans
    from backend.src.utils.resolver import resolve_spans

    resolved, _ = resolve_spans(spans)
    output, _, _ = apply_policy(text, resolved)
    assert "ПІБ: [ОСОБА_1]" in output
    assert "[ОСОБА_1] виписано" in output  # "Івана Васильовича"


# --- patterns found on real scanned registry files (synthetic names) --------


@pytest.mark.parametrize(
    ("text", "name"),
    [
        # Handwritten capitals below a Ukrainian consent-form caption, OCR'd.
        (
            "Лікар, який надав згоду (П.І.Б прописними літерами)\nКоВАЛЕНКО МаРІЯ ПЕТРіВНА\nПідпис",
            "КоВАЛЕНКО МаРІЯ ПЕТРіВНА",
        ),
        # A name above "ПІБ лікаря, …", with a stray slash from the form line.
        ("КоВАЛЕНКО Мар / ПЕТРІВНА\nПІБ лікаря, який надав згоду", "КоВАЛЕНКО Мар / ПЕТРІВНА"),
        # A name above an English caption.
        (
            "MARIA KOVALENKO\nPhysician who got the consent (name in capital letters)",
            "MARIA KOVALENKO",
        ),
        # Initials with a Latin look-alike "A" and no final dot.
        ("КЕРІВНИК ВІДДІЛУ, проф.\nСидоренко І.A.\nМ.П.", "Сидоренко І.A."),
        ("фамилия, имя, отчество больного Сидоренко А.В, код", "Сидоренко А.В"),
        # OCR splits a patronymic off with a comma.
        ("19SP000001 Сидоренко Олексій, Петрович", "Сидоренко Олексій, Петрович"),
        # Russian patronymic ending and a line break inside "(Л.М.\nЛевицька)".
        (
            "ТІБ пацієнта Ковальова Татьяна Анатольевна\n(заповнюється",
            "Ковальова Татьяна Анатольевна",
        ),
        ("экспрессией CD56» (Л.М.\nЛевицька). Гистологические", "Л.М.\nЛевицька"),
        # OCR noise in the caption ("П.1.Б") and a stray "(" before the name.
        ("згоду (П.1.Б прописними літерами)\n(Коваленко Т. В.\nПідпис особи", "Коваленко Т. В."),
        ("Коваленко Т. В\nТІБ лікаря, який надав згоду", "Коваленко Т. В"),
        # A surname after an academic title, no initials.
        ("РОНЦ ім. Блохіна + №443/10 (проф Коваленко.) - класична лімфома", "Коваленко"),
        ("консультація доц. Петренко О.В. рекомендовано", "Петренко О.В."),
        # Handwritten initials, OCR'd in lowercase after a Ukrainian label.
        ("ID .....\nІніціали sor\nЛокальний №", "sor"),
    ],
)
def test_names_from_scanned_registry_forms(text, name):
    assert name in _detect(text).get("PERSON_NAME", set()), _detect(text)


def test_ocr_garbled_handwritten_name_is_caught():
    from backend.src.utils.propagation import propagate_spans

    text = "ПІБ: Сидоренко Олександр Петрович\nНомер пацієнта\nособ сидмок Олешандр\nДата візиту"
    spans = asyncio.run(RuleBasedDetector().detect(text)).spans
    extra = {span.text for span in propagate_spans(text, spans)}
    assert {"Олешандр", "сидмок"} <= extra, extra
    assert "Дата" not in extra and "візиту" not in extra


def test_initials_without_dots_follow_a_found_surname():
    from backend.src.utils.propagation import propagate_spans

    text = "Лікар Коваленко А.В.\nЛікар радіонуклідної діагностики Коваленко А В\n"
    spans = asyncio.run(RuleBasedDetector().detect(text)).spans
    extra = {span.text for span in propagate_spans(text, spans)}
    assert "А В" in extra, extra


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("Олександр Коваленко, лікар-хірург.", "Олександр Коваленко"),
        ("передано Коваленку Олександру для контролю", "Коваленку Олександру"),
        ("ОЛЬГА НОВОСАД", "ОЛЬГА НОВОСАД"),
        ("Надія Петрівна прийшла на огляд.", "Надія Петрівна"),
        ("Пациентка Татьяна Ивановна жалоб не предъявляет.", "Татьяна Ивановна"),
        ("Пацієнтку Ольгу Коваленко оглянуто.", "Ольгу Коваленко"),
        ("Олександр Матвійчук прийшов.", "Олександр Матвійчук"),
    ],
)
def test_first_name_list_finds_unlabelled_names(text, expected):
    assert expected in _detect(text).get("PERSON_NAME", set()), _detect(text)


@pytest.mark.parametrize(
    "text",
    [
        "Віра в одужання зберігається.",
        "Читає Роман Толстого.",
        "Хворий Іван скаржиться.",
        "Київ Україна",
    ],
)
def test_first_name_list_leaves_ordinary_words(text):
    found = _detect(text).get("PERSON_NAME", set())
    assert not any(word in name for name in found for word in ("Віра", "Роман", "Київ")), found


def test_stamp_place_is_not_a_name():
    names = _detect("КЕРІВНИК ВІДДІЛУ, проф.\nМ.П.\nТелефн відділення (044) 257-21-56").get(
        "PERSON_NAME", set()
    )
    assert not any("М.П." in name for name in names), names


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("Sincerely, Nataliia Shevchak", "Nataliia Shevchak"),
        (
            "Physician who got the consent (name in capital letters)... Natalico Shevrak",
            "Natalico Shevrak",
        ),
        ("Signed by Olha Kovalenko yesterday.", "Olha Kovalenko"),
        ("З повагою,\nОлена Бондар", "Олена Бондар"),
    ],
)
def test_latin_and_letter_names(text, expected):
    assert any(expected in name for name in _detect(text).get("PERSON_NAME", set())), _detect(text)


def test_english_words_are_not_names():
    found = _detect("The Project Trial Office. Roman Holiday. Will Smith").get("PERSON_NAME", set())
    assert not any(word in name for name in found for word in ("Project", "Roman")), found


def test_ocr_misread_initials_are_masked():
    from backend.src.utils.propagation import propagate_spans

    text = "Patient\nID.. 0016 TCELL\nInitials KLM\nKLN\nCode."
    spans = asyncio.run(RuleBasedDetector().detect(text)).spans
    assert "KLN" in {span.text for span in propagate_spans(text, spans)}


def test_medical_adjectives_are_not_patronymics():
    text = (
        "Анапластичниа великоклітинна лімфома, має місце анапластична лімфома. "
        "Найкраціа Висока діавностична цінність. Клінічна картина типова."
    )
    assert "PERSON_NAME" not in _detect(text), _detect(text)


def test_badly_garbled_handwritten_surname_is_caught():
    from backend.src.utils.propagation import propagate_spans

    text = (
        "ПІБ пацієнта Гринчей Василь Петрович\n"
        "Підпис пацієнта Поринчей\n"
        "25.10.2019р. Горинчем .... (дд/мм/рр)\n"
        "Номер пацієнта\nГриней\nЛІБ\n"
        "інна - долька\n"
        "Проведено ПЕТ-КТ. Результат Ед. Миколаївська область, село Петрівка."
    )
    text += "\nПідпис особи, яка заповнювала цю інформовану згоду. Горинчем\n"
    spans = asyncio.run(RuleBasedDetector().detect(text)).spans
    every = spans + propagate_spans(text, spans)
    found = {s.text for s in every if s.entity_type == "PERSON_NAME"}
    assert sum(s.text == "Горинчем" for s in every) == 2  # both occurrences
    for garbled in ("Поринчей", "Горинчем", "Гриней", "інна"):
        assert any(garbled in item for item in found), (garbled, found)
    for word in ("Проведено", "Результат", "Миколаївська"):
        assert not any(word in item for item in found), (word, found)


def test_single_initial_after_surname():
    names = _detect("Консультація: лікар Семенова Т. рекомендовано контроль").get(
        "PERSON_NAME", set()
    )
    assert "Семенова Т." in names, names
    for noise in (
        "Рецидив І. Лікування",
        "Проспект В. Лобановського",
        "З. Консультация",
        "М. Київ",
    ):
        assert "PERSON_NAME" not in _detect(noise), (noise, _detect(noise))


def test_form_words_are_never_surnames():
    text = "фамилия больного Сидоренко А.В.\nЛікар, який надав згоду\nЛікар Коваленко О.П."
    names = _detect(text).get("PERSON_NAME", set())
    assert not any(name.endswith("Лікар") or name.startswith("Лікар") for name in names), names
    assert "Коваленко О.П." in names


def test_form_fields_and_ocr_noise():
    text = (
        "Patient\nID..0012TCELL\nInitials. SOP\nLocal Code SOP\n"
        "Institution: Regional Clinical Hospital, Lviv\n"
        "ЛІБ: Сидоренко Олексій Петрович  Дата народження 18-06-1985\n"
        "Nº дослідження: 19SP000001\nБлок 12345/21:\nНомер телефону 0671234-567\n"
        "e-mail: someone@ example.com\n"
    )
    found = _detect(text)
    assert {"0012TCELL", "19SP000001", "12345/21"} <= found["ID_NUMBER"]
    assert "SOP" in found["PERSON_NAME"]
    assert "Сидоренко Олексій Петрович" in found["PERSON_NAME"]
    assert "18-06-1985" in found["DATE_OF_BIRTH"]
    assert "0671234-567" in found["PHONE"]
    assert "someone@ example.com" in found["EMAIL"]
    assert "Regional Clinical Hospital, Lviv" in found["ORGANIZATION"]
    assert "ID_NUMBER" not in _detect("Кількість блоків 0")


def test_propagation_reaches_garbled_and_unlabelled_occurrences():
    from backend.src.utils.propagation import propagate_spans

    text = (
        "ПІБ: Сидоренко Олексій Петрович\nНомер пацієнта\n0012\n"
        "Patient 0012TCEL\nПІДПИС: СидОРЕНКО ОЛЕКСІЙ\nДата народження: 18.06.1985\n"
        "Число, місяць, рік народження 18.06.1985/"
    )
    spans = asyncio.run(RuleBasedDetector().detect(text)).spans
    extra = {span.text for span in propagate_spans(text, spans)}
    covered = {span.text for span in spans} | extra
    # Found by the first-name list or by propagation — either way covered.
    assert any("СидОРЕНКО" in item for item in covered), covered
    assert any("ОЛЕКСІЙ" in item for item in covered), covered
    assert "18.06.1985" in covered


# --- scanned PDFs: the original page with names blacked out -----------------


def _scanned_pdf(lines: list[str]) -> bytes:
    """An image-only PDF (a 'scan') of Cyrillic text."""
    from PIL import Image, ImageDraw, ImageFont

    from backend.src.utils.pdf_export import _font_bytes

    font = ImageFont.truetype(io.BytesIO(_font_bytes()), 34)
    page = Image.new("RGB", (1654, 2339), "white")
    draw = ImageDraw.Draw(page)
    for index, line in enumerate(lines):
        draw.text((140, 200 + index * 70), line, fill="black", font=font)
    buffer = io.BytesIO()
    page.save(buffer, format="PDF", resolution=200)
    return buffer.getvalue()


@pytest.fixture()
def local_ocr(monkeypatch):
    from backend.src.services.local_ocr import available_backend

    monkeypatch.setenv("APP_INPUT_FORMATS", "pdf")
    monkeypatch.setenv("OCR_ENGINE", "local")
    monkeypatch.setenv("SCANNED_PDF_EXPORT", "original")
    get_settings.cache_clear()
    if available_backend(get_settings()) is None:
        pytest.skip("no on-device OCR on this machine")


def test_scanned_export_keeps_the_original_page_and_hides_names(local_ocr, client):
    from pypdf import PdfReader

    from backend.src.services.local_ocr import LocalOCRService

    pdf = _scanned_pdf(
        [
            "ВИПИСКА ІЗ МЕДИЧНОЇ КАРТИ",
            "ПІБ: Сидоренко Олексій Петрович",
            "Дата народження: 14.03.1965",
            "Діагноз: гострий калькульозний холецистит.",
            "Лікар, який надав згоду (П.І.Б прописними літерами)",
            "КОВАЛЕНКО МАРІЯ ІВАНІВНА",
            "Підпис лікаря, який надав згоду",
        ]
    )
    body = client.post(
        "/api/v1/anonymize", files={"file": ("scan.pdf", pdf, "application/pdf")}
    ).json()
    assert body["source_type"] == "pdf-ocr"
    response = client.post(
        "/api/v1/export/pdf",
        files={"file": ("scan.pdf", pdf, "application/pdf")},
        data={"request_id": body["request_id"], "overrides": "[]"},
    )
    assert response.status_code == 200, response.text
    reader = PdfReader(io.BytesIO(response.content))
    # Image only: the original pixels, no text layer to leak from.
    assert all(not (page.extract_text() or "").strip() for page in reader.pages)

    import pypdfium2

    image = pypdfium2.PdfDocument(response.content)[0].render(scale=200 / 72).to_pil()
    read_back = "\n".join(line.text for line in LocalOCRService(get_settings())._recognize(image))
    for name in ("Сидоренко", "Олексій", "КОВАЛЕНКО", "МАРІЯ"):
        assert name not in read_back, name
    for kept in ("холецистит", "14.03.1965", "ВИПИСКА"):
        assert kept in read_back, kept


def test_scanned_export_falls_back_instead_of_failing(local_ocr, client, monkeypatch):
    """A bug in the original-page export must not cost the user the output:
    the verified reconstruction is served instead of a 500."""
    from backend.src.routers.v1.endpoints import export as export_endpoint

    def broken(*args, **kwargs):
        raise ValueError("simulated bug")

    monkeypatch.setattr(export_endpoint, "redact_scanned_original", broken)
    pdf = _scanned_pdf(["ПІБ: Сидоренко Олексій Петрович", "Діагноз: гострий холецистит."])
    body = client.post(
        "/api/v1/anonymize", files={"file": ("scan.pdf", pdf, "application/pdf")}
    ).json()
    response = client.post(
        "/api/v1/export/pdf",
        files={"file": ("scan.pdf", pdf, "application/pdf")},
        data={"request_id": body["request_id"], "overrides": "[]"},
    )
    assert response.status_code == 200, response.text
    assert "Сидоренко" not in _pdf_text(response.content)


def test_unexpected_errors_carry_a_reference(client, monkeypatch):
    from backend.src.routers.v1.endpoints import status as status_endpoint

    def broken(*args, **kwargs):
        raise RuntimeError("secret document text must not leak")

    monkeypatch.setattr(status_endpoint, "parse_profiles", broken)
    monkeypatch.setenv("OCR_ENGINE", "llm_vision")
    get_settings.cache_clear()
    from fastapi.testclient import TestClient

    from backend.src.main import app

    with TestClient(app, raise_server_exceptions=False) as raw:
        response = raw.get("/api/v1/status")
    assert response.status_code == 500
    body = response.json()
    assert body["detail"] == "Internal server error." and len(body["ref"]) == 6
    assert "secret" not in response.text


async def test_ocr_garbage_and_form_words_are_not_names():
    """Tesseract output on handwriting: captions and letter runs are no names."""
    from backend.src.utils.rules import RuleBasedDetector

    text = "ПІБ пацієнта ПРРРРРРР РРРИР\nНомер пацієнта\nНомер\nПІБ: Сидоренко Олександр Петрович"
    names = {
        s.text
        for s in (await RuleBasedDetector().detect(text)).spans
        if s.entity_type.value == "PERSON_NAME"
    }
    assert "Сидоренко Олександр Петрович" in names
    assert not any("РРРР" in n or n == "Номер" for n in names), names
