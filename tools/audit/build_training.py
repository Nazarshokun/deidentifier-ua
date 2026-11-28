"""Turn an audit run into training data for a small name-detection model.

Labels per document:
    names the rules masked
  + "possibly missed" cards the reviewer confirmed (✓)
  − "check" cards the reviewer rejected (✗, i.e. a rule over-masked)

Privacy: every labelled name is replaced by a made-up Ukrainian name of the
same shape (initials stay initials, case and patronymic style are kept), so
the model learns WHERE names occur — captions, form fields, OCR noise — never
WHO the patients are. Output stays on this computer.

Writes GLiNER's training format: {"tokenized_text": [...], "ner": [[i, j, "person"]]}.

    uv run python tools/audit/build_training.py --audit "<audit output folder>" \\
        --decisions "<confirmed_patterns.json>" --output train.json
"""

import argparse
import json
import random
import re
from pathlib import Path

DATA = Path(__file__).resolve().parents[2] / "backend" / "src" / "utils" / "data"


def _load(name: str) -> list[str]:
    return [
        line.strip()
        for line in (DATA / name).read_text(encoding="utf-8").splitlines()
        if line.strip() and not line.startswith("#")
    ]


# Made-up replacement names come from open lists (dict_uk, Wikidata, CC0
# top names): ~27,000 surnames and ~10,000 first names, so the model sees what
# Ukrainian and Russian names look like in general, not a handful of examples.
SURNAMES = _load("training_surnames.txt")
FIRST = _load("training_first_names.txt")
PATRONYMIC = [
    name + suffix
    for name in FIRST
    if name[-1] in "бвгґджзклмнпрстфхцчшщ" and len(name) >= 4
    for suffix in ("ович", "івна", "овна", "евич", "евна")
]
WORD = re.compile(r"\S+")


def _fake_like(original: str, rng: random.Random) -> str:
    """A made-up name with the original's shape (word count, initials, case)."""
    parts = original.split()
    out = []
    for index, part in enumerate(parts):
        letters = re.sub(r"[^\w]", "", part)
        if len(letters) <= 2 or re.fullmatch(r"(?:\w\.){1,3}\w?\.?", part):
            replacement = ".".join(rng.choice("АБВГДІКЛМОПСТ") for _ in letters) + (
                "." if part.endswith(".") else ""
            )
        elif re.search(r"(ович|евич|івна|ївна|овна|евна)\W*$", part, re.IGNORECASE):
            replacement = rng.choice(PATRONYMIC)
        elif index == 0 and len(parts) > 1:
            replacement = rng.choice(SURNAMES)
        else:
            replacement = rng.choice(FIRST if index else SURNAMES)
        if part.isupper():
            replacement = replacement.upper()
        elif part[:1].islower():
            replacement = replacement.lower()
        is_initials = replacement.endswith(".") or len(letters) <= 2
        trailing = "" if is_initials else re.match(r".*?([,.;:)]*)$", part).group(1)
        out.append(replacement + trailing)
    return " ".join(out)


def _substitute(text: str, spans: list[tuple[int, int]], rng: random.Random):
    """Replace every span with a fake name; return new text and new spans."""
    spans = sorted(set(spans))
    merged: list[list[int]] = []
    for start, end in spans:
        if merged and start <= merged[-1][1]:
            merged[-1][1] = max(merged[-1][1], end)
        else:
            merged.append([start, end])
    pieces, new_spans, position, shift = [], [], 0, 0
    for start, end in merged:
        fake = _fake_like(text[start:end], rng)
        pieces.append(text[position:start])
        new_start = start + shift
        pieces.append(fake)
        new_spans.append((new_start, new_start + len(fake)))
        shift += len(fake) - (end - start)
        position = end
    pieces.append(text[position:])
    return "".join(pieces), new_spans


def _to_examples(text: str, spans: list[tuple[int, int]], max_words: int = 180):
    """Line-aligned windows in GLiNER's token format."""
    tokens = [(m.start(), m.end(), m.group()) for m in WORD.finditer(text)]
    examples, window = [], []
    line_breaks = {i for i, char in enumerate(text) if char == "\n"}

    def flush():
        if not window:
            return
        words = [t[2] for t in window]
        ner = []
        for start, end in spans:
            inside = [i for i, t in enumerate(window) if t[0] < end and start < t[1]]
            if inside:
                ner.append([inside[0], inside[-1], "person"])
        examples.append({"tokenized_text": words, "ner": ner})

    for token in tokens:
        window.append(token)
        at_line_end = token[1] in line_breaks
        if len(window) >= max_words and at_line_end:
            flush()
            window = []
    flush()
    return examples


# --- synthetic practice examples ---------------------------------------------------

_TEMPLATES = [
    "ПІБ: {full}",
    "ПІБ пацієнта {full}",
    "Пацієнт (П.І.Б.): {full}",
    "Лікуючий лікар: {short}",
    "Зав. відділення: {initials_first}",
    "Лікар {short} Номер телефону",
    "ЛІКУЮЧИЙ ЛІКАР\n{short}",
    "Лікар, який надав інформовану згоду (П.І.Б прописними літерами)\n{caps}",
    "Особа, яка заповнювала цю інформовану згоду (П.І.Б прописними літерами)\n{caps}",
    "{caps}\nPhysician who got the consent (name in capital letters)",
    "фамилия, имя, отчество больного {short}, код",
    "{full}, 58 лет, 23.05.1958 г.р.",
    "Пацієнтку {first_acc} {last} оглянуто.",
    "передано {last_dat} {first_dat} для контролю",
    "Хворий {full} поступив у відділення.",
    "(Л.М. {last}). Гістологічні препарати переглянуто",
    "Номер пацієнта\n0012\n{noisy}\nДата візиту",
    "Підпис лікаря {noisy}",
    "Ініціали {initials_plain}",
    "консультація: проф. {initials_first}, к.мед.н.",
    "{full}\n(заповнюється пацієнтом)",
]
_LATIN = {
    "а": "a",
    "е": "e",
    "о": "o",
    "р": "p",
    "с": "c",
    "і": "i",
    "у": "y",
    "х": "x",
    "А": "A",
    "О": "O",
    "Т": "T",
    "Н": "H",
}


def _noisy(name: str, rng: random.Random) -> str:
    """OCR-style damage: random capitals, Latin look-alikes, a dropped letter."""
    out = []
    for char in name:
        roll = rng.random()
        if roll < 0.12 and char.isalpha():
            out.append(char.swapcase())
        elif roll < 0.2 and char in _LATIN:
            out.append(_LATIN[char])
        elif roll < 0.23 and char.isalpha() and len(name) > 5:
            continue
        else:
            out.append(char)
    return "".join(out)


def _synthetic(rng: random.Random, count: int):
    examples = []
    for _ in range(count):
        last, first, patr = rng.choice(SURNAMES), rng.choice(FIRST), rng.choice(PATRONYMIC)
        initials = f"{first[0]}.{patr[0]}."
        values = {
            "full": f"{last} {first} {patr}",
            "short": f"{last} {initials}",
            "initials_first": f"{initials} {last}",
            "caps": f"{last} {first} {patr}".upper(),
            "noisy": _noisy(f"{last} {first}", rng),
            "initials_plain": (first[0] + patr[0] + last[0]),
            "last": last,
            "first_acc": first[:-1] + "у" if first.endswith("а") else first + "а",
            "last_dat": last + "у" if last[-1] not in "аяоеієї" else last,
            "first_dat": first + "у" if first[-1] not in "аяоеієї" else first[:-1] + "і",
        }
        template = rng.choice(_TEMPLATES)
        # Fill every slot; the label covers all of them (they are adjacent).
        text, cursor, first_start, last_end = "", 0, None, None
        for slot in re.finditer(r"\{(\w+)\}", template):
            text += template[cursor : slot.start()]
            if first_start is None:
                first_start = len(text)
            text += values[slot.group(1)]
            last_end = len(text)
            cursor = slot.end()
        text += template[cursor:]
        span = (first_start, last_end)
        examples += _to_examples(text, [span])
    return examples


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument(
        "--audit", required=True, nargs="+", help="one or more audit output folders"
    )
    parser.add_argument("--decisions", help="confirmed_patterns.json exported from review.html")
    parser.add_argument("--output", required=True, help="training file (JSON)")
    parser.add_argument("--test-output", help="held-out documents (JSON), never trained on")
    parser.add_argument("--test-files", nargs="*", default=[], help="file names to hold out")
    parser.add_argument("--synthetic", type=int, default=3000, help="synthetic practice examples")
    parser.add_argument("--seed", type=int, default=7)
    args = parser.parse_args()

    verdicts = {}
    if args.decisions:
        for case in json.loads(Path(args.decisions).read_text(encoding="utf-8")).get("cases", []):
            if "id" in case:
                verdicts[case["id"]] = case["verdict"]

    rng = random.Random(args.seed)
    train, test = [], []
    stats = {"documents": 0, "held_out": 0, "names": 0, "confirmed_misses": 0, "rejected": 0}
    for folder in args.audit:
        for line in (Path(folder) / "documents.jsonl").read_text(encoding="utf-8").splitlines():
            record = json.loads(line)
            labels = {tuple(span) for span in record["rule_names"]}
            for (start, end, kind), card_id in zip(
                record["candidates"], record.get("cards", []), strict=False
            ):
                verdict = verdicts.get(card_id)
                if kind == "missed" and verdict == "name":
                    labels.add((start, end))
                    stats["confirmed_misses"] += 1
                elif kind == "check" and verdict == "not":
                    labels.discard((start, end))
                    stats["rejected"] += 1
            text, spans = _substitute(record["text"], list(labels), rng)
            held_out = record["file"] in args.test_files
            target = test if held_out else train
            for example in _to_examples(text, spans):
                example["doc"] = f"{folder}:{record['file']}"
                target.append(example)
            stats["held_out" if held_out else "documents"] += 1
            stats["names"] += len(spans)
    synthetic = _synthetic(rng, args.synthetic)
    for example in synthetic:
        example["doc"] = "synthetic"
    train += synthetic
    rng.shuffle(train)
    Path(args.output).write_text(json.dumps(train, ensure_ascii=False), encoding="utf-8")
    if args.test_output:
        Path(args.test_output).write_text(json.dumps(test, ensure_ascii=False), encoding="utf-8")
    print(
        json.dumps(
            stats
            | {"train_windows": len(train), "test_windows": len(test), "synthetic": len(synthetic)},
            ensure_ascii=False,
        )
    )


if __name__ == "__main__":
    main()
