"""Ukrainian rule-based recognizers for structured identifiers.

Same contract as the German rules in `rules.py` (which imports this list and
runs both): context-aware where a bare number would be ambiguous, horizontal
whitespace only inside a field, code-point offsets into the unmodified source.

Covered: Ukrainian dates (numeric and with genitive month names, "р." suffix),
"1965 р.н." birth years, +380 / 0XX phone numbers, РНОКПП (ІПН) with its
checksum, УНЗР, passports (book and ID card), labelled medical-record /
referral / declaration numbers, e-Health referral codes, ЄДРПОУ, addresses
(вул./просп./пров. …, буд./кв., м./с./смт, область/район, postal codes),
healthcare institutions (КНП «…», лікарня №, ЦПМСД, відділення, палата) and
person names (labelled fields, patronymics, surname + initials).
"""

import re

from ..schemas.entities import EntityType
from .rule_base import HSPACE, HSPACE_CHARS, Rule

_UC = "А-ЯІЇЄҐ"
_LC = "а-яіїєґ"
# Apostrophe variants Ukrainian text uses inside words (Мар'яна, В’ячеслав).
_APOS = "'’ʼ`"
_UP = rf"[{_UC}]"
_LOW = rf"[{_LC}{_APOS}]"
# A capitalized Cyrillic word, optionally double-barrelled (Квітка-Основ'яненко).
_CAP_WORD = rf"{_UP}{_LOW}+(?:-{_UP}{_LOW}+)?"
_H = HSPACE

_DAY = r"(?:0?[1-9]|[12]\d|3[01])"
_MONTH_NUM = r"(?:0?[1-9]|1[0-2])"
_MONTH_GEN = (
    r"(?:січня|лютого|березня|квітня|травня|червня|липня|серпня|вересня|жовтня|листопада|грудня)"
)
_YEAR = r"(?:19|20)\d{2}"
_YEAR_SUFFIX = rf"(?:{_H}?(?:р\.|року|рік))?"
_NUMERIC_DATE_UK = rf"{_DAY}[./]{_MONTH_NUM}[./](?:{_YEAR}|\d{{2}})(?!\d){_YEAR_SUFFIX}"
_WRITTEN_DATE_UK = rf"«?{_DAY}»?{_H}+{_MONTH_GEN}{_H}+{_YEAR}{_YEAR_SUFFIX}"
# Lab and registry systems print "18-06-1985"; with a four-digit year only, so
# a range like "2-3" or a fraction never reads as a date.
_DASHED_DATE_UK = rf"{_DAY}-{_MONTH_NUM}-{_YEAR}(?!\d)"
_ANY_DATE_UK = (
    rf"(?:{_WRITTEN_DATE_UK}|{_NUMERIC_DATE_UK}|{_DASHED_DATE_UK}|{_YEAR}-\d{{2}}-\d{{2}})"
)

_DOB_LABEL_UK = (
    r"(?:дата\s+народження|д\.\s?н\.|д/н|народи(?:вся|лася|вся/лася)|рік\s+народження|р\.\s?н\.)"
)

_PHONE_LABEL_UK = (
    r"(?:тел(?:ефон)?(?:и)?\.?|моб(?:ільний)?\.?(?:\s+тел\.?)?|конт(?:актний)?\.?\s+тел(?:ефон)?\.?"
    r"|факс|viber|telegram|whatsapp)"
)
# +380 XX XXX XX XX in any common grouping, or a domestic 0XX number.
_PHONE_UA_INTL = rf"\+?380[\d{HSPACE_CHARS}()\-]{{8,14}}\d"
_PHONE_UA_DOMESTIC = rf"(?<![\d+])\(?0\d{{2}}\)?[{HSPACE_CHARS}\-]?\d{{3}}[{HSPACE_CHARS}\-]?\d{{2}}[{HSPACE_CHARS}\-]?\d{{2}}(?!\d)"

_ID_LABEL_UK = (
    r"(?:№\s*(?:медичної\s+)?карт(?:и|ки)(?:\s+[{lc}]+){{0,3}}"
    r"|(?:медична|мед\.|амбулаторна|стаціонарна)\s+карт(?:а|ка)(?:\s+[{lc}]+){{0,3}}\s*№?"
    r"|карт(?:а|ка)\s+(?:стаціонарного|амбулаторного)\s+(?:хворого|пацієнта)\s*№?"
    r"|історі[яї]\s+хвороби\s*№?|і\.\s?х\.\s*№?"
    r"|(?:номер|№|ID|ід\.?)\s+пацієнта|ідентифікатор\s+пацієнта"
    r"|(?:номер|№)\s+(?:направлення|декларації|рецепта|протоколу|договору|полісу|справи|запису)"
    r"|направлення\s*№|декларація\s*№|рецепт\s*№|протокол\s*№|поліс\s*№|договір\s*№"
    r"|(?:страховий\s+)?поліс|код\s+ЄДРПОУ|ЄДРПОУ|епізод\s*(?:№|ID)"
    r"|(?:лабораторний\s+)?(?:номер|№)\s+(?:зразка|проби|аналізу|дослідження)"
    r"|реєстраційний\s+номер|реєстр\.\s?№"
    # Pathology / lab reports. OCR renders "№" as "N°", "Nº", "No", "Ме" or "Мо".
    r"|(?:№|N[º°o]\.?|Ме|Мо)\s*(?:дослідження|біопсії|зразка|блоку|замовлення)"
    r"|(?:дослідження|біопсія|замовлення)\s*№|дані\s+дослідження|блок(?:и|у)?(?![{lc}]))"
).format(lc=_LC)
_ID_VALUE = r"([A-Za-zА-ЯІЇЄҐ0-9](?:[A-Za-zА-ЯІЇЄҐ0-9\-/.]{0,23}[A-Za-zА-ЯІЇЄҐ0-9])?)"
_TAX_LABEL = (
    r"(?:РНОКПП|ІПН|ідент(?:ифікаційний)?\.?\s+(?:код|номер)|податковий\s+номер"
    r"|реєстраційний\s+номер\s+облікової\s+картки\s+платника\s+податків)"
)
_PASSPORT_LABEL = r"(?:паспорт(?:а)?(?:\s+громадянина\s+України)?|ID-?картка|id-?картка|серія)"

_STREET_PREFIX = (
    r"(?:вул(?:иця|иці|ицю)?\.?|просп(?:ект|екті)?\.?|пр-т|пров(?:улок|улку)?\.?"
    r"|бульв(?:ар|арі)?\.?|бул\.|пл(?:оща|ощі)?\.|площа|шосе|узвіз|наб(?:ережна|ережній)?\.?"
    r"|майдан|мкр\.?|мікрорайон|ж/м|житловий\s+масив|тупик|в'їзд|проїзд)"
)
# The street name: up to four words (capitalized, ordinals like "50-річчя",
# or the lowercase connectors of "Героїв України" style names).
_STREET_NAME = rf"(?:{_CAP_WORD}|\d{{1,3}}-[{_LC}]+|[{_UC}]{{2,5}})(?:{_H}+(?:{_CAP_WORD}|[{_UC}]{{2,5}}|\d{{1,3}}-[{_LC}]+|ім\.|імені)){{0,3}}"
_HOUSE = (
    rf"(?:,?{_H}*(?:буд(?:инок)?\.?|б\.)?{_H}*\d{{1,4}}(?:-?[{_LC}А-Я](?![{_LC}])|/\d{{1,3}})?)"
)
_FLAT = rf"(?:,?{_H}*(?:кв(?:артира)?\.?|к\.){_H}*\d{{1,4}}[{_LC}]?)"
_SETTLEMENT_PREFIX = r"(?:м\.|місто|с\.|село|смт\.?|селище(?:\s+міського\s+типу)?|сел\.|с-ще|хутір)"

_ORG_FORM = (
    r"(?:КНП|КП|КЗ|ДУ|ДЗ|ДП|ТОВ|ПП|ПрАТ|АТ|ДНП|КНМП|ЗОЗ|ФОП|МЦ|ЦПМСД|НДІ|ННЦ|ОКЛ|МКЛ|ЦРЛ|ОДКЛ)"
)
_QUOTED = r"[«\"“„][^»\"”\n]{2,120}[»\"”]"
_FACILITY_ADJ = (
    r"(?:[Мм]іська|[Оо]бласна|[Рр]айонна|[Цц]ентральна|[Дд]итяча|[Кк]лінічна|[Уу]нівер[сc]итетська"
    r"|[Пп]рофесорська|[Вв]ійськов(?:а|ий)|[Нн]аціональн(?:ий|а)|[Рр]егіональн(?:ий|а)"
    r"|[Мм]ісько?ї|[Оо]бласно?ї|[Рр]айонно?ї|[Кк]лінічно?ї)"
)
_FACILITY_NOUN = (
    r"(?:лікарн(?:я|і|ю|ею)|поліклінік(?:а|и|у|ою|і)|шпитал(?:ь|ю|і)|госпітал(?:ь|ю|і)"
    r"|диспансер(?:у|і)?|амбулаторі(?:я|ї|ю)|центр(?:у|і)?|клінік(?:а|и|у|ою|і)|санаторі(?:й|ю)"
    r"|пологов(?:ий|ого)\s+будин(?:ок|ку)|інститут(?:у|і)?|медичн(?:ий|ого)\s+центр(?:у)?)"
)
_UNIT_ADJ = rf"[{_UC}{_LC}][{_LC}]+(?:не|ве|че|ке|ле|ре|те|зе|се)"  # хірургічне, терапевтичне, …
_UNIT_TAIL = rf"(?:{_H}+(?!(?:з|до|на|у|в|від|для|після|та|і|й|де|що)\b)[{_LC}{_APOS}\-]+){{1,5}}"

_NAME_LABEL_UK = (
    # ПІБ plus its usual OCR misreadings (Latin I, "ЛІБ", "П1Б").
    r"(?:П[ІI1]Б|ЛІБ|П\.\s?І\.\s?Б\.|Прізвище,?\s+ім[{apos}]я(?:,?\s+по\s+батькові)?|Прізвище"
    r"|Пацієнт(?:ка)?|Хвор(?:ий|а)|Лікар(?:-[{lc}]+)?|Лікуючий\s+лікар|Черговий\s+лікар"
    r"|Зав(?:ідувач)?\.?\s+відділення(?:м)?|Головний\s+лікар|Медична\s+сестра|Медсестра"
    r"|Виконавець|Виконав(?:ла)?|Направив(?:ла)?|Підпис|Опікун|Законний\s+представник"
    r"|Контактна\s+особа|Родич(?:і)?|Мати|Батько|Чоловік|Дружина|Син|Донька"
    # Russian-language forms, still common in Ukrainian records.
    r"|Ф\.?\s?И\.?\s?О\.?|[Фф]амилия(?:,?\s+имя(?:,?\s+отчество)?)?(?:\s+больного|\s+больной)?"
    r"|[Бб]ольно(?:й|го)|[Вв]рач)"
).format(apos=_APOS, lc=_LC)
_PATRONYMIC = (
    rf"{_UP}{_LOW}+(?:ович|евич|євич|йович|ійович|івна|ївна|овна|евна|инична)"
    r"(?:а|у|ем|ові|і|и|у|ою|ій)?"
)
# OCR mixes in Latin look-alikes ("І.A." with a Latin A) — initials accept both.
_INIT = r"[А-ЯІЇЄҐABCEHIKMOPTX]"
# Capitalized words of form labels and headings that are never surnames, even
# right after a pair of initials ("Сидоренко А.В.\nЛікар …").
NOT_SURNAMES = (
    "Лікар|Лікаря|Лікуючий|Врач|Пацієнт|Пацієнтка|Пацієнта|Хворий|Хвора|Дата|Підпис|Подпись"
    "|Діагноз|Диагноз|Номер|Медична|Медичний|Відділення|Заклад|Завідувач|Головний|Особа"
    "|Телефон|Телефн|Тел|Адреса|Місце|Стать|Вік|Висновок|Заключение|Рекомендовано|Протокол|Виписка"
    # Section headings that follow a signature block ("О. В.\nРезультати").
    "|Результати|Результат|Результаты|Рекомендації|Анамнез|Обстеження|Лікування|Проведено"
    "|Проведене|Проведення|Скарги|Стан|Призначення|Дослідження|Діагностика|Примітка"
)
# Words that precede a single capital + dot without being a surname:
# "Рецидив І." (a stage), "Проспект В." (a street).
_NOT_BEFORE_INITIAL = (
    "Прізвище|Фамилия|Рецидив|Стадія|Стадия|Ступінь|Степень|Група|Группа|Тип|Клас|Класс|Проспект|Вулиця|Улица"
    "|Провулок|Переулок|Бульвар|Площа|Площадь|Блок|Корпус|Секція|Секция|Палата|Фаза|Етап|Этап"
)
_INITIALS = rf"{_INIT}\.{_H}?(?:{_INIT}\.)?"

UK_RULES: list[Rule] = [
    # ── dates ────────────────────────────────────────────────────────────
    Rule(
        "uk.dob.labelled.v1",
        re.compile(_DOB_LABEL_UK + r"\s*[:\-–]?\s*(" + _ANY_DATE_UK + r")", re.IGNORECASE),
        EntityType.DATE_OF_BIRTH,
        0.97,
        group=1,
    ),
    Rule(
        # "Петренко І.В., 1965 р.н." — the year comes before its label.
        "uk.dob.year_rn.v1",
        re.compile(rf"\b({_YEAR}){_H}?(?:р\.{_H}?н\.|року\s+народження)"),
        EntityType.DATE_OF_BIRTH,
        0.95,
        group=1,
    ),
    Rule(
        "uk.date.written.v1",
        re.compile(rf"(?<!\w){_WRITTEN_DATE_UK}", re.IGNORECASE),
        EntityType.OTHER_DATE,
        0.90,
    ),
    Rule(
        "uk.date.numeric.v1",
        re.compile(
            rf"(?<![\d.]){_DAY}[./]{_MONTH_NUM}[./](?:{_YEAR}|\d{{2}})(?![\d])(?:{_H}?р\.)?"
            rf"|(?<![\d\-]){_DASHED_DATE_UK}"
        ),
        EntityType.OTHER_DATE,
        0.88,
    ),
    # ── age ──────────────────────────────────────────────────────────────
    Rule(
        "uk.age.labelled.v1",
        re.compile(
            rf"(?:[Вв]ік|у\s+віці|віком)\s*[:\-–]?\s*(\d{{1,3}}(?:{_H}*(?:років|роки|рік|р\.|міс(?:яців|\.)?))?)"
        ),
        EntityType.AGE,
        0.90,
        group=1,
    ),
    Rule(
        # "Пацієнт 59 років", "хвора, 47 р." — a person noun right before it.
        "uk.age.person.v1",
        re.compile(
            rf"(?:[Пп]ацієнт(?:ка|ові|у|а)?|[Хх]вор(?:ий|а|ому|ій)|[Чч]оловік|[Жж]інка|[Дд]итина)"
            rf"[,{HSPACE_CHARS}]+(\d{{1,3}}{_H}*(?:років|роки|рік|р\.|міс(?:яців|\.)))"
        ),
        EntityType.AGE,
        0.88,
        group=1,
    ),
    Rule(
        "uk.age.years_old.v1",
        re.compile(
            rf"\b(\d{{1,3}}-?{_H}?(?:річн(?:ий|а|ого|ої|ому|ій|им|ою)|літн(?:ій|я|ього|ьої)))\b"
        ),
        EntityType.AGE,
        0.85,
        group=1,
    ),
    # ── phones ───────────────────────────────────────────────────────────
    Rule(
        "uk.phone.labelled.v1",
        re.compile(
            rf"(?<!\w){_PHONE_LABEL_UK}\s*[:.]?\s*(\+?[\d(][\d{HSPACE_CHARS}()/\-]{{4,20}}\d)",
            re.IGNORECASE,
        ),
        EntityType.PHONE,
        0.95,
        group=1,
    ),
    Rule("uk.phone.intl.v1", re.compile(_PHONE_UA_INTL), EntityType.PHONE, 0.92),
    Rule("uk.phone.domestic.v1", re.compile(_PHONE_UA_DOMESTIC), EntityType.PHONE, 0.85),
    Rule(
        # A Ukrainian mobile in any (or broken) grouping: "0671234-567".
        "uk.phone.mobile_any.v1",
        re.compile(r"(?<![\d+])0(?:39|50|6[3678]|73|9[1-9])(?:[ \t\-]?\d){7}(?!\d)"),
        EntityType.PHONE,
        0.85,
    ),
    # ── national identifiers ─────────────────────────────────────────────
    Rule(
        "uk.id.rnokpp.labelled.v1",
        re.compile(_TAX_LABEL + r"\s*[:№]?\s*(\d{10})(?!\d)", re.IGNORECASE),
        EntityType.ID_NUMBER,
        0.97,
        group=1,
        metadata={"subtype": "rnokpp"},
    ),
    Rule(
        # Unlabelled 10-digit numbers only when the РНОКПП checksum holds
        # (see `valid_rnokpp`); a phone rule wins over it on equal offsets.
        "uk.id.rnokpp.checksum.v1",
        re.compile(r"(?<![\d+\-])\d{10}(?![\d\-])"),
        EntityType.ID_NUMBER,
        0.80,
        metadata={"subtype": "rnokpp"},
        validator="rnokpp",
    ),
    Rule(
        "uk.id.unzr.v1",
        re.compile(r"(?<!\d)(?:19|20)\d{2}(?:0[1-9]|1[0-2])(?:0[1-9]|[12]\d|3[01])-\d{5}(?!\d)"),
        EntityType.ID_NUMBER,
        0.95,
        metadata={"subtype": "unzr"},
    ),
    Rule(
        "uk.id.passport_book.v1",
        re.compile(rf"(?<![{_UC}{_LC}A-Za-z])[{_UC}]{{2}}{_H}?№?{_H}?\d{{6}}(?!\d)"),
        EntityType.ID_NUMBER,
        0.88,
        metadata={"subtype": "passport"},
    ),
    Rule(
        "uk.id.passport_labelled.v1",
        re.compile(
            _PASSPORT_LABEL + rf"\s*[:№]?\s*((?:[{_UC}]{{2}}{_H}?)?№?{_H}?\d{{6,9}})(?!\d)",
            re.IGNORECASE,
        ),
        EntityType.ID_NUMBER,
        0.95,
        group=1,
        metadata={"subtype": "passport"},
    ),
    Rule(
        # e-Health electronic referral / prescription numbers: XXXX-XXXX-XXXX-XXXX.
        "uk.id.ehealth_code.v1",
        re.compile(r"(?<![\w-])[0-9A-ZА-Я]{4}(?:-[0-9A-ZА-Я]{4}){3}(?![\w-])"),
        EntityType.ID_NUMBER,
        0.88,
        metadata={"subtype": "ehealth"},
    ),
    Rule(
        "uk.id.labelled.v1",
        # A record number always has a digit: "Номер пацієнта\nГриней" is a
        # name on the next line (OCR'd handwriting), not the number.
        re.compile(rf"(?<!\w){_ID_LABEL_UK}\s*[:№#]?\s*(?=[^\s]*\d){_ID_VALUE}", re.IGNORECASE),
        EntityType.ID_NUMBER,
        0.93,
        group=1,
    ),
    Rule(
        # Lab accession codes: "21SP000123", OCR'd as "215Р000123" (Cyrillic Р).
        "uk.id.accession.v1",
        re.compile(r"(?<![\w-])\d{1,4}[A-ZА-ЯІ]{1,4}\d{4,8}(?![\w-])"),
        EntityType.ID_NUMBER,
        0.85,
        metadata={"subtype": "accession"},
    ),
    Rule(
        # A bare "№ 1234/56" — in a clinical letter almost always a record,
        # referral or protocol number. Three digits minimum keeps "№ 1" (a
        # list item, ward or hospital number) out; those have their own rules.
        "uk.id.numero.v1",
        re.compile(rf"№{_H}*(\d{{3,}}(?:[\-/.]\d+)*[{_LC}A-Za-z]?)"),
        EntityType.ID_NUMBER,
        0.75,
        group=1,
    ),
    # ── addresses ────────────────────────────────────────────────────────
    Rule(
        "uk.address.street.v1",
        re.compile(
            rf"(?<!\w){_STREET_PREFIX}{_H}*{_STREET_NAME}(?:{_HOUSE}{_FLAT}?)?",
        ),
        EntityType.ADDRESS,
        0.90,
        metadata={"subtype": "street"},
    ),
    Rule(
        "uk.address.house_flat.v1",
        re.compile(rf"(?<!\w)(?:буд(?:инок)?\.|б\.){_H}*\d{{1,4}}[{_LC}]?(?:{_FLAT})?"),
        EntityType.ADDRESS,
        0.85,
        metadata={"subtype": "street"},
    ),
    Rule(
        "uk.address.settlement.v1",
        re.compile(
            rf"(?<!\w){_SETTLEMENT_PREFIX}{_H}*"
            # Not a capitalized adjective of the -чна/-ічна kind: "с." before
            # one is an OCR'd symbol, not a village ("с. Морфологічна").
            rf"(?!{_UP}{_LOW}*(?:ічн|ічн|чн)(?:а|ий|е|і)\b){_CAP_WORD}(?:{_H}+{_CAP_WORD})?"
        ),
        EntityType.ADDRESS,
        0.88,
        metadata={"subtype": "city"},
    ),
    Rule(
        "uk.address.region.v1",
        re.compile(
            rf"\b{_UP}{_LOW}+(?:ська|цька|зька|ська|ої|ської|цької|ий|ого|ський|цький)"
            rf"{_H}+(?:обл(?:асть|асті)?\.?|р-ну?|район(?:у|і)?|громад(?:а|и|і)|ОТГ|ТГ)"
        ),
        EntityType.ADDRESS,
        0.85,
        metadata={"subtype": "region"},
    ),
    Rule(
        # An oblast named by its adjective alone, in any case form — OCR of a
        # table cell often separates "Дніпропетровська" from "область".
        "uk.address.oblast.v1",
        re.compile(
            r"(?<![\w-])(?:Вінницьк|Волинськ|Дніпропетровськ|Донецьк|Житомирськ|Закарпатськ"
            r"|Запорізьк|Івано-Франківськ|Київськ|Кіровоградськ|Луганськ|Львівськ|Миколаївськ"
            r"|Одеськ|Полтавськ|Рівненськ|Сумськ|Тернопільськ|Харківськ|Херсонськ|Хмельницьк"
            r"|Черкаськ|Чернівецьк|Чернігівськ)(?:а|ої|ій|у|ою|ий|ого|ому|ім|им)(?![\w])"
        ),
        EntityType.ADDRESS,
        0.80,
        metadata={"subtype": "region"},
    ),
    Rule(
        "uk.address.postal.v1",
        re.compile(
            rf"(?<!\d)\d{{5}}(?!\d),?{_H}+(?=(?:{_SETTLEMENT_PREFIX}|Україна|{_UP}{_LOW}+))"
            rf"(?:{_SETTLEMENT_PREFIX}{_H}*)?(?:Україна|{_CAP_WORD})"
        ),
        EntityType.ADDRESS,
        0.88,
        metadata={"subtype": "postal_code"},
    ),
    Rule(
        "uk.address.postal_after.v1",
        re.compile(rf"(?:Україна|{_CAP_WORD}),{_H}*(\d{{5}})(?!\d)"),
        EntityType.ADDRESS,
        0.85,
        group=1,
        metadata={"subtype": "postal_code"},
    ),
    # ── organizations ────────────────────────────────────────────────────
    Rule(
        "uk.org.quoted.v1",
        re.compile(
            rf"(?<!\w){_ORG_FORM}{_H}*{_QUOTED}(?:(?:{_H}+[{_UC}{_LC}{_APOS}\-]+){{1,3}}?{_H}+(?:ради|МОЗ|України|НАМН(?:{_H}+України)?))?"
        ),
        EntityType.ORGANIZATION,
        0.92,
        metadata={"subtype": "institution"},
    ),
    Rule(
        "uk.org.numbered.v1",
        re.compile(rf"(?<!\w)(?:{_ORG_FORM}|{_FACILITY_NOUN}){_H}*№{_H}*\d{{1,3}}\b"),
        EntityType.ORGANIZATION,
        0.88,
        metadata={"subtype": "institution"},
    ),
    Rule(
        "uk.org.facility.v1",
        re.compile(
            rf"(?<!\w)(?:{_UP}{_LOW}+(?:ська|цька|зька|ської|цької)?{_H}+)?{_FACILITY_ADJ}"
            rf"(?:{_H}+{_FACILITY_ADJ})?{_H}+(?:[{_LC}]+(?:на|ної|ий|ого){_H}+)?{_FACILITY_NOUN}"
            rf"(?:{_H}*№{_H}*\d{{1,3}})?(?:{_H}+(?:ім\.|імені){_H}+{_CAP_WORD}(?:{_H}+{_CAP_WORD}){{0,2}})?"
        ),
        EntityType.ORGANIZATION,
        0.85,
        metadata={"subtype": "institution"},
    ),
    Rule(
        "uk.org.department.v1",
        re.compile(
            rf"(?<![{_LC}{_UC}])(?:{_UNIT_ADJ}{_H}+)?[Вв]ідділенн(?:я|і|ям)(?:{_H}*№{_H}*\d{{1,3}}|{_UNIT_TAIL})"
            rf"|(?<![{_LC}{_UC}]){_UNIT_ADJ}{_H}+[Вв]ідділенн(?:я|і|ям)"
            rf"|(?<![{_LC}{_UC}])(?:[Кк]афедр(?:а|и|і)|[Лл]абораторі(?:я|ї)){_UNIT_TAIL}"
        ),
        EntityType.ORGANIZATION,
        0.80,
        metadata={"subtype": "department"},
    ),
    Rule(
        "uk.org.ward.v1",
        re.compile(
            rf"(?<!\w)(?:[Пп]алат(?:а|і|у)|[Кк]орпус(?:і)?|[Пп]оверх(?:і)?){_H}*№?{_H}*\d{{1,4}}[{_LC}А-Я]?\b"
        ),
        EntityType.ORGANIZATION,
        0.75,
        metadata={"subtype": "ward"},
    ),
    # ── English labels of international registry / study forms ───────────
    Rule(
        "uk.form.initials.v1",
        # Handwritten initials OCR reads in any case ("Ініціали sor").
        re.compile(
            r"(?<!\w)(?:(?:Patient\s+)?Initials|Ініціали|Инициалы)[\s.:…_]*"
            r"([A-Za-zА-ЯІЇЄҐа-яіїєґ]{2,4}|(?:[A-ZА-ЯІЇЄҐ]\.){2,3})(?![\w])"
        ),
        EntityType.PERSON_NAME,
        0.90,
        group=1,
        metadata={"subtype": "initials"},
    ),
    Rule(
        "uk.form.patient_id.v1",
        re.compile(
            r"(?<!\w)(?:Patient\s*(?:ID|No\.?|Number|Code)|Local\s+Code|Subject\s+(?:ID|No\.?)"
            r"|Study\s+(?:ID|No\.?)|UPN|ID)[.:#\s]*([A-Z0-9][A-Z0-9\-/]{2,20})(?![\w])"
        ),
        EntityType.ID_NUMBER,
        0.88,
        group=1,
    ),
    Rule(
        "uk.form.institution.v1",
        re.compile(
            rf"(?<!\w)(?:Institution|Hospital|Centre|Center|Site|Заклад|Установа)"
            rf"{_H}*[:.]{_H}*(?!\[)([^\n]{{3,100}}?)(?={_H}*(?:\n|$))"
        ),
        EntityType.ORGANIZATION,
        0.85,
        group=1,
        metadata={"subtype": "institution"},
    ),
    Rule(
        "uk.form.dob_en.v1",
        re.compile(
            r"(?:Date\s+of\s+birth|DOB|Birth\s+date)\s*[.:]?\s*"
            r"(\d{1,2}[./\-]\d{1,2}[./\-](?:19|20)?\d{2}|\d{4}-\d{2}-\d{2})",
            re.IGNORECASE,
        ),
        EntityType.DATE_OF_BIRTH,
        0.95,
        group=1,
    ),
    Rule(
        # A handwritten name on the line ABOVE its caption — "(name in capital
        # letters)", "Signature of …", "Physician who …", "ПІБ, підпис".
        "uk.form.name_above_caption.v1",
        re.compile(
            rf"(?m)^{_H}*([A-Za-zА-ЯІЇЄҐа-яіїєґ{_APOS}.\-]+(?:{_H}+/?{_H}*[A-Za-zА-ЯІЇЄҐа-яіїєґ{_APOS}.\-]+){{1,4}}){_H}*\n"
            rf"(?=[^\n]*(?:name\s+in\s+capital|[Ss]ignature\s+of|[Pp]hysician\s+who|[Ss]taff\s+member\s+who"
            r"|[ПТЛ]\.?\s?[ІI1]\.?\s?Б\.?,?\s+(?:підпис|лікаря|особи|пацієнта|батьків|опікуна)"
            r"|прізвище\s+та\s+ініціали))"
        ),
        EntityType.PERSON_NAME,
        0.85,
        group=1,
        metadata={"subtype": "form_caption"},
    ),
    Rule(
        # The handwritten name on the line BELOW its caption — the Ukrainian
        # consent forms: "Лікар, який надав … (П.І.Б прописними літерами)".
        "uk.form.name_below_caption.v1",
        re.compile(
            r"(?mi)(?:[ПТЛ]\.?\s?[ІI1]\.?\s?Б\.?[^\n]{0,40}|прописними\s+літерами[^\n]{0,5}"
            r"|name\s+in\s+capital\s+letters[^\n]{0,5})\n"
            rf"{_H}*[•·\-–(]?{_H}*(?!(?:Підпис|Signature|Особа|Дата|Date|Лікар|Physician)\b)"
            rf"([A-Za-zА-ЯІЇЄҐа-яіїєґ{_APOS}/.\-]{{2,}}(?:{_H}+[A-Za-zА-ЯІЇЄҐа-яіїєґ{_APOS}/.\-]{{2,}}){{1,3}}){_H}*$"
        ),
        EntityType.PERSON_NAME,
        0.85,
        group=1,
        metadata={"subtype": "form_caption"},
    ),
    Rule(
        # Прізвище Ім'я ПО-БАТЬКОВІ in capitals or OCR's mixed case
        # ("НоВОСАВ ОкОТА ІГОРіВНА"): the patronymic ending is the signal.
        "uk.name.patronymic_anycase.v1",
        re.compile(
            rf"(?i)(?<![а-яіїєґa-z])[а-яіїєґ{_APOS}]{{2,}}{_H}+[а-яіїєґ{_APOS}]{{2,}}{_H}+"
            rf"[а-яіїєґ{_APOS}]+(?:ович|евич|євич|йович|івна|ївна|овна|евна|инична)(?:а|у|ем|і|и|ою|ій)?(?![а-яіїєґ])"
        ),
        EntityType.PERSON_NAME,
        0.80,
        metadata={"subtype": "patronymic"},
    ),
    Rule(
        # The name on the SAME line after a caption: "(name in capital
        # letters)... Natalico Shevrak", "(П.І.Б прописними літерами) Коваль О.".
        "uk.form.name_after_caption.v1",
        re.compile(
            rf"(?i:name\s+in\s+capital\s+letters|прописними\s+літерами|печатными\s+буквами)\)?"
            rf"[{HSPACE_CHARS}.…_:]*([A-Za-zА-ЯІЇЄҐ][A-Za-zА-ЯІЇЄҐа-яіїєґ{_APOS}.\-]+"
            rf"(?:{_H}+[A-Za-zА-ЯІЇЄҐ][A-Za-zА-ЯІЇЄҐа-яіїєґ{_APOS}.\-]*){{1,3}})"
        ),
        EntityType.PERSON_NAME,
        0.85,
        group=1,
        metadata={"subtype": "form_caption"},
    ),
    Rule(
        # The signature line of a letter: "Sincerely, Nataliia Shevchak".
        "uk.name.letter_closing.v1",
        re.compile(
            rf"(?i:sincerely|kind\s+regards|best\s+regards|yours\s+(?:sincerely|faithfully)|з\s+повагою|с\s+уважением)"
            rf"[,{HSPACE_CHARS}]*\n?{_H}*([A-ZА-ЯІЇЄҐ][A-Za-zА-ЯІЇЄҐа-яіїєґ{_APOS}.\-]+"
            rf"(?:{_H}+[A-ZА-ЯІЇЄҐ][A-Za-zА-ЯІЇЄҐа-яіїєґ{_APOS}.\-]*){{1,2}})"
        ),
        EntityType.PERSON_NAME,
        0.88,
        group=1,
        metadata={"subtype": "letter_closing"},
    ),
    Rule(
        # A relative noted with the relation: "Ніна - донька", "Олег (син)".
        # OCR variants of the relation word included ("долька").
        "uk.name.relative.v1",
        re.compile(
            rf"(?<![{_UC}{_LC}])([{_UC}{_LC}][{_LC}{_APOS}]{{2,}})\s*[-–—(,]\s*"
            r"(?:донька|дочка|долька|дочь|син|сын|дружина|жена|чоловік|муж|мати|мама|мать|батько"
            r"|отец|сестра|брат|онук|онука|внук|внучка|невістка|зять)\b",
            re.IGNORECASE,
        ),
        EntityType.PERSON_NAME,
        0.85,
        group=1,
        metadata={"subtype": "relative"},
    ),
    Rule(
        # OCR breaks e-mail addresses around the "@": "clinic@ example.com".
        "uk.email.ocr_spaced.v1",
        re.compile(r"[A-Za-z0-9._%+\-]+\s?@\s?[A-Za-z0-9.\-]+\.[A-Za-z]{2,}"),
        EntityType.EMAIL,
        0.95,
    ),
    # ── person names ─────────────────────────────────────────────────────
    Rule(
        # "ПІБ: Петренко Іван Васильович", "Лікар: Коваль О.М." — the value
        # runs to the end of the line, never past it.
        "uk.name.labelled.v1",
        re.compile(
            rf"(?<!\w){_NAME_LABEL_UK}(?:\s*\([{_LC}]+\))?{_H}*[:\-–]?{_H}*"
            rf"((?:{_CAP_WORD}|{_INITIALS})(?:{_H}+(?:{_CAP_WORD}|{_INITIALS})){{0,3}})"
        ),
        EntityType.PERSON_NAME,
        0.92,
        group=1,
        metadata={"subtype": "labelled"},
    ),
    Rule(
        # Ім'я + по батькові (± прізвище): the patronymic suffix is the signal.
        "uk.name.patronymic.v1",
        re.compile(
            # The optional comma: OCR splits "Олександр, Вікторович".
            rf"(?<![{_UC}{_LC}])(?:{_CAP_WORD}{_H}+)?{_CAP_WORD},?{_H}+{_PATRONYMIC}"
            rf"(?:{_H}+{_CAP_WORD}(?=[\s,.;:)]|$))?"
        ),
        EntityType.PERSON_NAME,
        0.90,
        metadata={"subtype": "patronymic"},
    ),
    Rule(
        # A surname after an academic or medical title: "(проф Левицька.)",
        # "д-р Коваленко", "доц. Петренко".
        "uk.name.title_surname.v1",
        re.compile(
            rf"(?<![{_UC}{_LC}])(?:[Пп]роф|[Дд]оц|[Дд]-р|[Аа]кад|к\.?\s?мед\.?\s?н|д\.?\s?мед\.?\s?н"
            rf"|[Пп]рофесор(?:а|ом|у)?|[Дд]оцент(?:а|ом|у)?)\.?,?{_H}+"
            rf"((?!(?:{NOT_SURNAMES})\b){_CAP_WORD}(?:{_H}+{_INITIALS})?)"
        ),
        EntityType.PERSON_NAME,
        0.88,
        group=1,
        metadata={"subtype": "title"},
    ),
    Rule(
        # One initial only: "лікар Коваль О.", "О. Коваленко" (idea from PIIUA,
        # Apache-2.0). Surname of 4+ letters, never a heading or role word, and
        # not part of a longer initials group.
        "uk.name.surname_one_initial.v1",
        # Only "Surname I." — the reverse "I. Word" is mostly list numbering,
        # "М. Київ" (м. = місто) or streets named after people.
        re.compile(
            rf"(?<![{_UC}{_LC}.])(?!(?:{NOT_SURNAMES}|{_NOT_BEFORE_INITIAL})\b)"
            rf"({_UP}{_LOW}{{3,}}(?:-{_UP}{_LOW}+)?){_H}+{_INIT}\.(?!{_H}?{_INIT}\.)(?![{_UC}{_LC}A-Za-z])"
        ),
        EntityType.PERSON_NAME,
        0.8,
        metadata={"subtype": "initials"},
    ),
    Rule(
        "uk.name.surname_initials.v1",
        # The second dot is optional: OCR and typists write "Сидоренко А.В,".
        re.compile(
            rf"(?<![{_UC}{_LC}])(?!(?:{NOT_SURNAMES})\b){_CAP_WORD}{_H}+{_INIT}\.{_H}?{_INIT}\.?"
            rf"(?![{_UC}{_LC}])"
        ),
        EntityType.PERSON_NAME,
        0.88,
        metadata={"subtype": "initials"},
    ),
    Rule(
        "uk.name.initials_surname.v1",
        # A line break may separate the initials from the surname ("(Л.М.\nЛевицька)").
        re.compile(
            # "М.П." is "місце печатки" (place for the stamp), never initials.
            rf"(?<![{_UC}{_LC}A-Za-z])(?!М\.{_H}?П\.){_INIT}\.{_H}?{_INIT}\.(?:{_H}|\n)?"
            rf"(?!(?:{NOT_SURNAMES})\b){_CAP_WORD}"
        ),
        EntityType.PERSON_NAME,
        0.88,
        metadata={"subtype": "initials"},
    ),
]


_RNOKPP_WEIGHTS = (-1, 5, 7, 9, 4, 6, 10, 5, 7)


def valid_rnokpp(value: str) -> bool:
    """Checksum of the Ukrainian taxpayer number (РНОКПП / ІПН)."""
    if len(value) != 10 or not value.isdigit():
        return False
    total = sum(int(d) * w for d, w in zip(value[:9], _RNOKPP_WEIGHTS, strict=True))
    return (total % 11) % 10 == int(value[9])


VALIDATORS = {"rnokpp": valid_rnokpp}
