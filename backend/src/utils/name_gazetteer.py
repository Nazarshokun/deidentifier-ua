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


def _not_a_name(word: str) -> bool:
    folded = word.casefold()
    return folded in _NOT_NAMES or any(folded.startswith(stem) for stem in _ROLE_STEMS)


_WORD = re.compile(r"[А-ЯІЇЄҐа-яіїєґ'’ʼ-]+")
_PATRONYMIC = re.compile(
    r"(?i)(?:ович|евич|євич|йович|івна|ївна|овна|евна|ична)(?:а|у|ем|і|и|ою|ій)?$"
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


def _stem(word: str) -> str:
    for ending in _ENDINGS:
        if word.endswith(ending) and len(word) - len(ending) >= 3:
            return word[: -len(ending)]
    return word


def is_first_name(word: str) -> bool:
    folded = word.casefold().replace("’", "'").replace("ʼ", "'")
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
            if word.casefold() in _AMBIGUOUS and not any(
                _PATRONYMIC.search(n.group()) for n in neighbours
            ):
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
