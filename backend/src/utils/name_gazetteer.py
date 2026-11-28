"""Person names found through a list of Ukrainian (and common Russian) first
names — the one detector that needs no label, patronymic or initials.

A capitalized word whose lemma is a known first name, in any grammatical case
("Олександра", "Ольгою"), next to another capitalized word on the same line
("Олександр Коваленко", "Коваленку Олександру", "ОЛЬГА НОВОСАД") is a person
name. First names that are also everyday words (Віра, Надія, Любов, Роман,
Лев …) count only next to a patronymic, so "Віра в одужання" or a "Роман"
in a list of books is left alone.

The list comes from VESUM / dict_uk (GPL-3.0), see data/uk_first_names.txt.
"""

import functools
import re
from pathlib import Path

from ..schemas.entities import EntitySpan, EntityType
from .rules_uk import NOT_SURNAMES

_DATA = Path(__file__).parent / "data" / "uk_first_names.txt"

# Ukrainian case endings, longest first (the stem logic of grounding.py).
_ENDINGS = (
    "ові",
    "еві",
    "єві",
    "ого",
    "ому",
    "ою",
    "ею",
    "єю",
    "ом",
    "ем",
    "єм",
    "ій",
    "ої",
    "ім",
    "им",
    "ую",
    "ий",
    "а",
    "я",
    "у",
    "ю",
    "е",
    "є",
    "и",
    "і",
    "ї",
    "о",
    "й",
    "ь",
)
# First names that are also common nouns or words of a clinical letter.
_AMBIGUOUS = {
    "віра",
    "надія",
    "любов",
    "роман",
    "лев",
    "слава",
    "мир",
    "влада",
    "злата",
    "мирослава",
    "вера",
    "надежда",
    "любовь",
    "лука",
    "марко",
    "ліна",
    "майя",
    "дана",
    "ада",
    "ліля",
    "лілія",
    "зоя",
    "алла",
    "інна",
    "яна",
    "ія",
    "ева",
    "єва",
    "нона",
    "ніка",
    "роза",
    "лада",
    "весна",
    "ангеліна",
    "кіра",
    "мая",
    "сила",
    "дарина",
    "квітка",
    "богдана",
}
_NOT_NAMES = {
    "лікар",
    "лікарка",
    "пацієнт",
    "пацієнтка",
    "пацієнтки",
    "пацієнтці",
    "хворий",
    "хвора",
    "хворої",
    "дата",
    "підпис",
    "діагноз",
    "номер",
    "відділення",
    "заклад",
    "україна",
    "київ",
    "лікування",
    "аналіз",
    "обстеження",
    "висновок",
    "медсестра",
    "сестра",
    "мати",
    "батько",
    "син",
    "донька",
    "пациент",
    "пациентка",
    "пациентке",
    "больной",
    "больная",
    "больного",
    "врач",
    "мать",
    "отец",
    "дочь",
    "сын",
    "профессор",
    "доцент",
    "проф",
    "академік",
} | {word.casefold() for word in NOT_SURNAMES.split("|")}
# Role and title words in any case form ("Пацієнтку", "Хворої", "Лікарем").
_ROLE_STEMS = (
    "пацієнт",
    "пациент",
    "хвор",
    "больн",
    "лікар",
    "врач",
    "медсестр",
    "сестр",
    "профес",
    "доцент",
    "завідувач",
    "заведующ",
    "керівник",
    "головн",
    "мати",
    "матер",
    "матір",
    "батьк",
    "дружин",
    "чоловік",
)


# Latin-script roles, titles and salutations (English and German letters).
_LATIN_NOT_NAMES = {
    "patient",
    "patientin",
    "patienten",
    "herr",
    "herrn",
    "frau",
    "dr",
    "prof",
    "mr",
    "mrs",
    "ms",
    "miss",
    "dear",
    "doctor",
    "physician",
    "staff",
    "member",
    "signature",
    "date",
    "institution",
    "hospital",
    "clinic",
    "klinik",
    "the",
    "and",
    "und",
    "von",
    "der",
    "die",
    "das",
    "sincerely",
    "regards",
    "attn",
    "office",
    "trial",
    "project",
    "study",
    "group",
    "center",
    "centre",
}


def _not_a_name(word: str) -> bool:
    folded = word.casefold()
    if folded in _LATIN_NOT_NAMES:
        return True
    return folded in _NOT_NAMES or any(folded.startswith(stem) for stem in _ROLE_STEMS)


_WORD = re.compile(r"[А-ЯІЇЄҐа-яіїєґA-Za-z'’ʼ-]+")
_LATIN = re.compile(r"^[A-Za-z'-]+$")

# Transliteration of the first-name list, so "Nataliia Shevchak" in an English
# letter is caught like "Наталія Шевчак". Each Cyrillic letter maps to its
# common Latin spellings: the official Ukrainian system (KMU 2010) plus the
# Russian-style and passport variants seen in medical correspondence.
_TRANSLIT = {
    "а": ["a"],
    "б": ["b"],
    "в": ["v"],
    "г": ["h", "g"],
    "ґ": ["g"],
    "д": ["d"],
    "е": ["e"],
    "є": ["ie", "ye", "e"],
    "ж": ["zh"],
    "з": ["z"],
    "и": ["y", "i"],
    "і": ["i"],
    "ї": ["i", "yi"],
    "й": ["i", "y", ""],
    "к": ["k"],
    "л": ["l"],
    "м": ["m"],
    "н": ["n"],
    "о": ["o"],
    "п": ["p"],
    "р": ["r"],
    "с": ["s"],
    "т": ["t"],
    "у": ["u"],
    "ф": ["f"],
    "х": ["kh", "h"],
    "ц": ["ts"],
    "ч": ["ch"],
    "ш": ["sh"],
    "щ": ["shch", "sch"],
    "ь": [""],
    "ю": ["iu", "yu", "u"],
    "я": ["ia", "ya", "a"],
    "ё": ["e", "yo"],
    "ы": ["y"],
    "э": ["e"],
    "ъ": [""],
    "'": [""],
    "’": [""],
    "ʼ": [""],
    "-": ["-"],
}
_MAX_VARIANTS = 12
_LATIN_AMBIGUOUS = {
    "roman",
    "vera",
    "lev",
    "mark",
    "dana",
    "ada",
    "lina",
    "maya",
    "zoya",
    "nika",
    "lada",
    "roza",
    "rosa",
    "kira",
    "slava",
    "nadia",
    "nadiya",
    "lyubov",
    "liubov",
}


def _latin_forms(name: str) -> set[str]:
    forms = [""]
    for char in name.casefold():
        options = _TRANSLIT.get(char, [char])
        forms = [f + o for f in forms for o in options][:_MAX_VARIANTS]
    return {f for f in forms if len(f) >= 3}


_PATRONYMIC = re.compile(
    r"(?i)(?:ович|евич|євич|йович|івна|ївна|овна|евна|инична)(?:а|у|ем|і|и|ою|ій)?$"
)


@functools.cache
def _first_names() -> tuple[frozenset[str], frozenset[str]]:
    lemmas = {
        line.strip().casefold()
        for line in _DATA.read_text(encoding="utf-8").splitlines()
        if line.strip() and not line.startswith("#")
    }
    stems = {_stem(lemma) for lemma in lemmas if len(_stem(lemma)) >= 3}
    return frozenset(lemmas), frozenset(stems)


@functools.cache
def _latin_first_names() -> frozenset[str]:
    lemmas, _ = _first_names()
    out: set[str] = set()
    for lemma in lemmas:
        out |= _latin_forms(lemma)
    return frozenset(out)


def _stem(word: str) -> str:
    for ending in _ENDINGS:
        if word.endswith(ending) and len(word) - len(ending) >= 3:
            return word[: -len(ending)]
    return word


def is_first_name(word: str) -> bool:
    # Abbreviations and stubs are never first names: "ПЕТ" (PET scan), "КТ",
    # "Ед" — even when the dictionary holds a short name spelled that way.
    letters = re.sub(r"[^\w]", "", word)
    if len(letters) < 3 or (letters.isupper() and len(letters) <= 4):
        return False
    folded = word.casefold().replace("’", "'").replace("ʼ", "'")
    if _LATIN.match(word):
        return folded in _latin_first_names()
    lemmas, stems = _first_names()
    if folded in lemmas:
        return True
    for ending in _ENDINGS:
        if folded.endswith(ending) and folded[: -len(ending)] in stems:
            return True
    return folded in stems


def _capitalized(word: str) -> bool:
    return word[:1].isupper() and len(word) >= 2


def gazetteer_names(text: str) -> list[EntitySpan]:
    spans: list[EntitySpan] = []
    for line_match in re.finditer(r"[^\n]+", text):
        line, offset = line_match.group(), line_match.start()
        words = list(_WORD.finditer(line))
        index = 0
        while index < len(words):
            word = words[index].group()
            if not _capitalized(word) or not is_first_name(word):
                index += 1
                continue
            neighbours = [
                words[j]
                for j in (index - 1, index + 1)
                if 0 <= j < len(words)
                and _capitalized(words[j].group())
                and not _not_a_name(words[j].group())
                and len(words[j].group()) >= 3
                # Only "Name Surname" with nothing but spaces between.
                and line[
                    min(words[j].end(), words[index].end()) : max(
                        words[j].start(), words[index].start()
                    )
                ].strip()
                == ""
            ]
            if not neighbours:
                index += 1
                continue
            ambiguous = word.casefold() in _AMBIGUOUS | _LATIN_AMBIGUOUS
            if ambiguous and not any(_PATRONYMIC.search(n.group()) for n in neighbours):
                index += 1
                continue
            start = min([words[index].start()] + [n.start() for n in neighbours])
            end = max([words[index].end()] + [n.end() for n in neighbours])
            spans.append(
                EntitySpan(
                    start=offset + start,
                    end=offset + end,
                    text=text[offset + start : offset + end],
                    entity_type=EntityType.PERSON_NAME,
                    confidence=0.85,
                    detector="rules",
                    metadata={"rule_id": "uk.name.first_name_list.v1", "subtype": "gazetteer"},
                )
            )
            index += 2
    return spans
