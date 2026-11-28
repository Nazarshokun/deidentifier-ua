"""The rule dataclass and whitespace classes shared by every rule set."""

import re
from dataclasses import dataclass, field

from ..schemas.entities import EntityType


@dataclass(frozen=True)
class Rule:
    rule_id: str
    pattern: re.Pattern[str]
    entity_type: EntityType
    confidence: float
    group: int = 0
    metadata: dict[str, str] = field(default_factory=dict)
    #: Name of a checksum validator in `rules_uk.VALIDATORS`; a match that
    #: fails it is dropped.
    validator: str = ""


# Horizontal whitespace only. A field never runs past the end of its line: with
# plain `\s` a multi-word city swallows the first word of the line below
# ("01307 Dresden\nPat"), and a wrapped phone number swallows the digits after
# the break. Not `[ \t]` — text extracted from PDFs is full of non-breaking
# spaces, and those do separate words.
HSPACE = r"[^\S\r\n]"
# The same idea for use INSIDE another character class, where `HSPACE` cannot
# go — a negated class does not nest, it would silently degrade into literals.
# Spelled out rather than derived: space, tab, and the non-breaking space that
# PDF extraction and typeset phone numbers are full of.
HSPACE_CHARS = r" \t\xa0"
