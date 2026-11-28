> [!CAUTION]
> **Research tool.** Its output does **not** establish legal anonymization.
> Review every result before the data leaves your team, and validate the
> quality on your own documents.

# Deidentifier UA — анонімізатор медичних PDF

A desktop app that removes **people's names** from Ukrainian (and Russian,
English) medical PDFs — scanned or text-based — entirely **on the user's
computer**. Drop PDFs in, review what was found, export the **original pages
with the names blacked out**.

- **Double-click app** for macOS (Apple Silicon) and Windows (installer, no
  administrator rights). No internet, no server, nothing leaves the computer.
- **Reads scans on the device:** Apple Live Text on macOS, bundled Tesseract
  (Ukrainian + English) on Windows.
- **Names only by default:** dates, record numbers, institutions and clinical
  text stay readable; every other type is detected too and can be hidden in
  one click ("Приховати всі").
- **Permanent redaction:** scanned pages are exported as flat images with the
  names painted out; text PDFs get true redaction. The export re-reads its own
  result and refuses rather than hand out a page where a name is still legible.

## Download and run

**Downloads:** open the **[Releases](https://github.com/Nazarshokun/deidentifier-ua/releases/latest)** page of this
repository (right column on the main page → *Releases*) and download the file
for your computer. The installers are not in the code files themselves.

### Windows — покроково

1. Відкрийте **[Releases](https://github.com/Nazarshokun/deidentifier-ua/releases/latest)** і завантажте
   **`Deidentifier-setup.exe`** (у розділі *Assets*).
2. Двічі клацніть завантажений файл.
3. Якщо з'явиться синє вікно «ОС Windows захистила цей ПК» — натисніть
   посилання **Докладніше**, потім кнопку **Виконати все одно**.
4. Пройдіть кроки інсталятора (права адміністратора не потрібні) і залиште
   галочку «Запустити Deidentifier».
5. Далі програма запускається з ярлика **Deidentifier** на робочому столі або в
   меню «Пуск».

Якщо кнопки «Виконати все одно» немає — комп'ютер керується IT-відділом,
який забороняє непідписані програми; зверніться до IT.

### macOS — покроково (Apple Silicon, macOS 13+)

1. Відкрийте **[Releases](https://github.com/Nazarshokun/deidentifier-ua/releases/latest)** і завантажте
   **`Deidentifier-mac.dmg`**.
2. Двічі клацніть `.dmg`, перетягніть **Deidentifier** у папку
   **Програми** (Applications).
3. Перший запуск: у «Програмах» **правий клік** на Deidentifier →
   **Відкрити** → **Відкрити**. (macOS 15: Системні параметри → Приватність і
   безпека → **Все одно відкрити**.)
4. Далі — звичайний подвійний клік.

### Робота з програмою

1. Відкриється маленьке вікно програми і сторінка в браузері.
2. Перетягніть один або кілька PDF на сторінку → **Анонімізувати**.
3. Перегляньте результат: імена замінено на `[ОСОБА_1]`, `[ОСОБА_2]`…;
   клік по типу внизу («Адреса», «Дата»…) → **Приховати всі** / **Залишити всі**.
4. **Експортувати** → PDF (для сканів — оригінальні сторінки з чорними
   прямокутниками на іменах) або текст.
5. Закінчили — **Завершити** у вікні програми. Якщо щось пішло не так —
   кнопка **Журнал** відкриває файл журналу (без імен і тексту документів).

Детальніше: [`desktop/README.uk.md`](desktop/README.uk.md). How the installers
are built: macOS locally (`desktop/deidentifier.spec`), Windows on GitHub
Actions (`.github/workflows/desktop-build.yml`, which installs the app and
tests the installed copy on a scanned page).

## How names are found

No model rewrites the document. Detectors only *propose* character spans;
deterministic code applies them to the unchanged source text, and an
independent validation pass re-checks the output.

```text
PDF → text layer or on-device OCR (word boxes)
    → rules: labels (ПІБ, Пацієнт, Лікар…), patronymics, initials,
      first-name list (VESUM/dict_uk, incl. Latin transliterations),
      titles, letter closings, relatives, form captions
    → propagation: every occurrence of a found name, declined forms,
      OCR look-alikes in handwritten fields
    → masking (names) → validation → review UI
    → export: black boxes on the original scan + form-layout blackouts for
      handwritten fields + re-OCR check
```

Optional detectors exist but are **off by default**, because on the measured
documents they found nothing the rules missed: an on-device Gemma model via
`llama-server`, and a fine-tuned GLiNER model (`ner`). Tools to audit documents
and train such a model locally live in [`tools/audit/`](tools/audit/).

## Development

```bash
uv sync && npm install
uv run pytest                         # backend + Ukrainian tests
npm run check && npm test && npm run build
uv run --group desktop pyinstaller desktop/deidentifier.spec   # desktop app
```

The web/Docker deployment of the original project still works; see
[`AGENTS.md`](AGENTS.md) and [`docs/`](docs/).

## Origin and licence

This project is **based on [KatherLab/deidentifier](https://github.com/KatherLab/deidentifier)**,
a German clinical-document anonymizer, and was substantially reworked for
Ukrainian PDF workflows: Ukrainian/Russian/Latin name recognition, on-device
OCR, original-scan redaction, the desktop apps, the names-only policy and the
review tools. Its architecture — detectors propose spans, deterministic code
applies them, an independent pass validates the output — comes from the
original, which in turn follows the approach of:

> Wiest IC, Leßmann M-E, Wolf F, Ferber D, Van Treeck M, Zhu J, Ebert MP,
> Westphalen CB, Wermke M, Kather JN. *Deidentifying Medical Documents with
> Local, Privacy-Preserving Large Language Models: The LLM-Anonymizer.* NEJM AI
> 2025;2(4):AIdbp2400537. [doi:10.1056/AIdbp2400537](https://doi.org/10.1056/AIdbp2400537)

Licensed under **AGPL-3.0-or-later**, like the original ([`LICENSE`](LICENSE)).
Original copyright and authorship are retained ([`CITATION.cff`](CITATION.cff));
third-party components and data sources are listed in
[`THIRD_PARTY_NOTICES.md`](THIRD_PARTY_NOTICES.md).
