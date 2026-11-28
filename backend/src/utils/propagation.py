"""Every occurrence of an identifier a detector found once.

A rule sees a patient number next to its label on one page; the same number
sits unlabelled in a footer, a fax header or a handwritten field that OCR read
badly. Detectors are context-bound, so they miss those — and the leakage pass
then flags the leftover as a HIGH residual. This step closes the gap before
transformation: the exact string of every detected identifier is searched for
in the whole document (whole words only) and each further occurrence becomes
its own span. Recall over precision: a string that was sensitive once is
treated as sensitive everywhere.
"""

import re

from ..schemas.entities import EntitySpan, EntityType
from .rules_uk import NOT_SURNAMES

# Too short to mean anything on its own ("12", "ТБ").
_MIN_LENGTH = 4
# Dates are kept by default policy and recur legitimately; the DOB is the one
# date propagated (as DOB) because it IS the identifier.
_SKIP_TYPES = {EntityType.OTHER_DATE}


def _min_length(span: EntitySpan) -> int:
    # Initials ("POV", "ІВ") are short but exactly as identifying as a name.
    if span.metadata.get("subtype") == "initials" and span.text.strip().isupper():
        return 2
    return _MIN_LENGTH


def _pattern(needle: str) -> str:
    body = r"\s+".join(re.escape(part) for part in needle.split())
    if needle.isdigit():
        # A number OCR glued to a word ("0012TCEL") is still the number; only
        # neighbouring DIGITS make it a different one.
        return r"(?<!\d)" + body + r"(?!\d)"
    return r"(?<!\w)" + body + r"(?!\w)"


def propagate_spans(text: str, spans: list[EntitySpan]) -> list[EntitySpan]:
    """Additional spans for further occurrences of already detected strings.

    An occurrence already covered by an ordinary date does not block it: the
    birth date read as "a date" elsewhere is still the birth date, and the
    resolver lets the more confident DOB span win on the same characters."""
    covered = sorted(
        (span.start, span.end) for span in spans if span.entity_type not in _SKIP_TYPES
    )
    seen: set[str] = set()
    extra = _exact_occurrences(text, spans, covered, seen)
    extra.extend(_name_token_spans(text, spans + extra, covered))
    extra.extend(_patronymic_tails(text, spans + extra, covered))
    garbled = _fuzzy_name_spans(text, spans + extra, covered)
    garbled += _fuzzy_initials(text, spans + extra + garbled, covered)
    extra.extend(garbled)
    # A garbled spelling found in a handwritten field can recur verbatim in
    # typed text elsewhere ("…згоду. Горинчем"): every new find once more.
    extra.extend(_exact_occurrences(text, garbled, covered, seen))
    return extra


def _exact_occurrences(text, spans, covered, seen) -> list[EntitySpan]:
    extra: list[EntitySpan] = []
    for span in sorted(spans, key=lambda s: (-s.confidence, s.start)):
        needle = span.text.strip()
        if span.entity_type in _SKIP_TYPES or len(needle) < _min_length(span) or needle in seen:
            continue
        seen.add(needle)
        for match in re.finditer(_pattern(needle), text):
            start, end = match.span()
            if any(c_start < end and start < c_end for c_start, c_end in covered):
                continue
            covered.append((start, end))
            metadata = {
                key: value
                for key, value in span.metadata.items()
                if key in ("tag_group", "role", "subtype")
            }
            metadata["grounding"] = "propagated"
            extra.append(
                EntitySpan(
                    start=start,
                    end=end,
                    text=text[start:end],
                    entity_type=span.entity_type,
                    confidence=span.confidence,
                    detector="propagation",
                    metadata=metadata,
                )
            )
    return extra


_INITIALS_TOKEN = re.compile(r"(?<![\w.])([A-ZА-ЯІЇЄҐ]{3,4})(?![\w.])")


def _fuzzy_initials(text, spans, covered) -> list[EntitySpan]:
    """Initials found once ("KLM") read one letter differently elsewhere
    ("KLN") by OCR — same length, one substitution, standing alone."""
    known = {
        span.text.strip(): span
        for span in spans
        if span.entity_type == EntityType.PERSON_NAME
        and span.metadata.get("subtype") == "initials"
        and re.fullmatch(r"[A-ZА-ЯІЇЄҐ]{3,4}", span.text.strip())
    }
    extra: list[EntitySpan] = []
    for match in _INITIALS_TOKEN.finditer(text):
        word = match.group(1)
        for initials, source in known.items():
            if (
                word != initials
                and len(word) == len(initials)
                and sum(a != b for a, b in zip(word, initials, strict=True)) == 1
            ):
                start, end = match.span(1)
                if any(c_start < end and start < c_end for c_start, c_end in covered):
                    break
                covered.append((start, end))
                extra.append(
                    EntitySpan(
                        start=start,
                        end=end,
                        text=word,
                        entity_type=EntityType.PERSON_NAME,
                        confidence=0.7,
                        detector="propagation",
                        metadata={"grounding": "fuzzy_initials", "subtype": "initials"},
                    )
                )
                break
    return extra


_WORD = re.compile(r"[А-ЯІЇЄҐа-яіїєґ'’ʼ]+")


def _distance(a: str, b: str, limit: int) -> int:
    """Levenshtein distance, giving up once it exceeds `limit`."""
    if abs(len(a) - len(b)) > limit:
        return limit + 1
    previous = list(range(len(b) + 1))
    for i, char_a in enumerate(a, 1):
        current = [i]
        for j, char_b in enumerate(b, 1):
            current.append(
                min(previous[j] + 1, current[j - 1] + 1, previous[j - 1] + (char_a != char_b))
            )
        if min(current) > limit:
            return limit + 1
        previous = current
    return previous[-1]


def _shares_core(word: str, token: str) -> bool:
    """Badly garbled handwriting ("Горинчем" for "Гринчей") still keeps a run
    of five letters from the name's core. Only for long names, similar word
    length, and never a common ending (-енко, -ович …)."""
    if len(token) < 7 or abs(len(word) - len(token)) > 2:
        return False
    core = token[:-1]
    # From the start of the name only (offset 0 or 1: the first letter is the
    # one OCR garbles most), never a run shared by chance mid-word.
    return any(core[i : i + 5] in word for i in range(min(2, len(core) - 4)))


_MAX_FIELD_WORDS = 6


def _short_line(text: str, position: int) -> bool:
    """True when the line holding `position` is a short field line."""
    start = text.rfind("\n", 0, position) + 1
    end = text.find("\n", position)
    line = text[start : end if end != -1 else len(text)]
    return len(line.split()) <= _MAX_FIELD_WORDS


def _fuzzy_name_spans(text, spans, covered) -> list[EntitySpan]:
    """Handwriting OCR misspells a name it has read correctly elsewhere
    ("Олешандр" for "Олександр"). Words within one (six or seven letters) or
    two (longer) edits of a found name part, same first letter, count as that
    name; and because a garbled name is usually garbled whole, the word right
    before or after such a match on the same line is taken along."""
    known: dict[str, EntitySpan] = {}
    for span in spans:
        if span.entity_type != EntityType.PERSON_NAME:
            continue
        for token in _WORD.findall(span.text):
            # Patronymics are left out: alone they identify no one, and they
            # look like place adjectives ("Миколаївна" ~ "Миколаївська").
            if _PATRONYMIC_TAIL.search(" " + token):
                continue
            if len(token) >= 6 and not _NOT_SURNAME.fullmatch(token):
                known.setdefault(token.casefold(), span)
    if not known:
        return []
    extra: list[EntitySpan] = []

    def add(start: int, end: int, source: EntitySpan) -> bool:
        if any(c_start < end and start < c_end for c_start, c_end in covered):
            return False
        covered.append((start, end))
        metadata = {k: v for k, v in source.metadata.items() if k in ("tag_group", "role")}
        metadata["grounding"] = "fuzzy_name"
        extra.append(
            EntitySpan(
                start=start,
                end=end,
                text=text[start:end],
                entity_type=EntityType.PERSON_NAME,
                confidence=0.7,
                detector="propagation",
                metadata=metadata,
            )
        )
        return True

    words = list(_WORD.finditer(text))
    for index, match in enumerate(words):
        word = match.group().casefold()
        if len(word) < 6 or word in known or _NOT_SURNAME.fullmatch(word):
            continue
        for token, source in known.items():
            limit = 1 if len(token) < 8 else 2
            if not _short_line(text, match.start()):
                break  # garbled names live in handwritten fields, not in prose
            close = token[0] == word[0] and _distance(word, token, limit) <= limit
            # Long names: OCR may garble the first letter too ("Поринчей").
            first_letter_off = len(token) >= 7 and _distance(word[1:], token[1:], 1) <= 1
            if close or first_letter_off or _shares_core(word, token):
                if add(*match.span(), source):
                    for neighbour in (index - 1, index + 1):
                        if 0 <= neighbour < len(words):
                            other = words[neighbour]
                            between = text[
                                min(other.end(), match.end()) : max(other.start(), match.start())
                            ]
                            if (
                                "\n" not in between
                                and len(other.group()) >= 4
                                and not _NOT_SURNAME.fullmatch(other.group())
                            ):
                                add(*other.span(), source)
                break
    return extra


# A patronymic right after a found name, also when OCR broke it apart
# ("Сидоренко Олександр В історович").
_PATRONYMIC_TAIL = re.compile(
    r"[ \t]+((?:[А-ЯІЇЄҐа-яіїєґ][ \t]+)?[А-ЯІЇЄҐа-яіїєґ'’]*"
    r"(?:ович|евич|євич|йович|івна|ївна|овна|евна|инична)(?:а|у|ем|і|и|ою|ій)?)(?![А-ЯІЇЄҐа-яіїєґ])",
    re.IGNORECASE,
)


# Initials after a found surname, with or without dots: "Мирна А В".
_INITIALS_TAIL = re.compile(
    r"[ \t]+([А-ЯІЇЄҐA-Z]\.?[ \t]?[А-ЯІЇЄҐA-Z]\.?)(?![А-ЯІЇЄҐа-яіїєґA-Za-z])"
)


def _patronymic_tails(text, spans, covered) -> list[EntitySpan]:
    extra: list[EntitySpan] = []
    for span in spans:
        if span.entity_type != EntityType.PERSON_NAME:
            continue
        match = _PATRONYMIC_TAIL.match(text, span.end) or _INITIALS_TAIL.match(text, span.end)
        if not match:
            continue
        start, end = match.span(1)
        if any(c_start < end and start < c_end for c_start, c_end in covered):
            continue
        covered.append((start, end))
        metadata = {k: v for k, v in span.metadata.items() if k in ("tag_group", "role")}
        metadata["grounding"] = "patronymic_tail"
        extra.append(
            EntitySpan(
                start=start,
                end=end,
                text=text[start:end],
                entity_type=EntityType.PERSON_NAME,
                confidence=0.8,
                detector="propagation",
                metadata=metadata,
            )
        )
    return extra


_NOT_SURNAME = re.compile(rf"(?i)(?:{NOT_SURNAMES})")
_CYRILLIC_WORD = re.compile(r"^[А-ЯІЇЄҐа-яіїєґ'’ʼ-]+$")
_MIN_NAME_TOKEN = 5


def _name_token_spans(text, spans, covered) -> list[EntitySpan]:
    """Parts of detected names found again in any letter case and case form.

    Handwriting OCR produces "СидОренко ОлЕксій" for a name a rule found as
    "Сидоренко Олександр" on a typed page. Each Cyrillic name part of five or
    more letters is searched case-insensitively, with Ukrainian case endings
    (the stem logic of LLM grounding), whole words only."""
    from .grounding import _UK_ENDING_RE, _confusable_pattern, _uk_stem

    extra: list[EntitySpan] = []
    tokens: dict[str, EntitySpan] = {}
    for span in spans:
        if span.entity_type != EntityType.PERSON_NAME:
            continue
        for token in span.text.split():
            token = token.strip(".,;:()")
            if (
                len(token) >= _MIN_NAME_TOKEN
                and _CYRILLIC_WORD.match(token)
                and not _NOT_SURNAME.fullmatch(token)
            ):
                tokens.setdefault(token.casefold(), span)
    for folded, source in tokens.items():
        stem = _uk_stem(folded)
        pattern = rf"(?<![\w'’ʼ]){_confusable_pattern(stem)}{_UK_ENDING_RE}(?![\w'’ʼ])"
        for match in re.finditer(pattern, text, re.IGNORECASE):
            start, end = match.span()
            if any(c_start < end and start < c_end for c_start, c_end in covered):
                continue
            covered.append((start, end))
            metadata = {
                key: value for key, value in source.metadata.items() if key in ("tag_group", "role")
            }
            metadata["grounding"] = "propagated_name_part"
            extra.append(
                EntitySpan(
                    start=start,
                    end=end,
                    text=text[start:end],
                    entity_type=EntityType.PERSON_NAME,
                    confidence=0.8,
                    detector="propagation",
                    metadata=metadata,
                )
            )
    return extra
