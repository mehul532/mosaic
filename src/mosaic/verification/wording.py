"""What a sentence says beyond the evidence it cites.

The rules accept only a restatement: the metric, value and period of one reported
fact, or the start of one source sentence in its own words. A faithful paraphrase
is rejected too. A rejected claim is cut from the memo and an approved false one is
printed, so the rules err on the side of rejecting.
"""

from __future__ import annotations

import re
from collections.abc import Iterable, Sequence
from datetime import date
from decimal import Decimal

from mosaic.domain.models import CalculationEvidence, FactEvidence

QUOTED_TEXT = re.compile(r"[\"“]([^\"”]{3,})[\"”]")
STATED_NUMBER = re.compile(
    r"(?<![\w.,])(?P<minus>[-\u2212]\s?)?[$\u20ac\u00a3]?(?P<digits>\d[\d,]*(?:\.\d+)?)"
    r"(?:\s?(?P<scale>trillion|billion|million|thousand|tn|bn|mn|[tbmk]))?\b",
    re.IGNORECASE,
)
SCALE_EXPONENTS = {
    **dict.fromkeys(("trillion", "tn", "t"), 12),
    **dict.fromkeys(("billion", "bn", "b"), 9),
    **dict.fromkeys(("million", "mn", "m"), 6),
    **dict.fromkeys(("thousand", "k"), 3),
}
MAX_ROUNDING = Decimal("0.05")
SENTENCE_BREAK = re.compile(r"(?<=[.!?])\s+")
CLAUSE_BREAK = re.compile(r"[;:()\u2013\u2014]|,(?!\d)")


def words(text: str) -> list[str]:
    """Lower-case words, with a possessive and a final "s" dropped and "%" spelled out."""

    plain = re.sub(r"['\u2019]s\b", "", text.lower()).replace("%", " percent ")
    return [_singular(word) for word in re.findall(r"\d[\d,.]*\d|\w+", plain)]


def _singular(word: str) -> str:
    return word[:-1] if len(word) > 3 and word.endswith("s") and not word.endswith("ss") else word


ARTICLES = frozenset(words("a an the"))
NEUTRAL = ARTICLES | frozenset(
    words(
        "and as at be been by for from had has have in is it its of on through to was were are "
        "amounted came company end ended ending equaled period posted recorded reported stood "
        "totaled totalled"
    )
)
ATTRIBUTION = frozenset(
    words(
        "according annual cited disclosed discussion filing form management noted quarterly "
        "report said says section stated states that this wrote 10 k q"
    )
)
# Leaving one of these out turns a guess, a condition or a denial into a fact.
QUALIFIERS = frozenset(
    words(
        "no not never neither nor without cannot could may might would should if unless except "
        "excluding until expect expected anticipate anticipated believe believed estimate "
        "estimated intend likely unlikely possible possibly potentially approximately nearly "
        "almost less fewer least t"  # "t" is what is left of "n't"
    )
)

MONTHS = (
    *("january", "february", "march", "april", "may", "june", "july"),
    *("august", "september", "october", "november", "december"),
)
ORDINALS = {"first": "1", "second": "2", "third": "3", "fourth": "4"}
ISO_DATE = re.compile(r"\b(\d{4})-(\d{2})-(\d{2})\b")
WRITTEN_DATE = re.compile(rf"\b({'|'.join(MONTHS)})\s+(\d{{1,2}})(?:,?\s+(\d{{4}}))?\b")
FISCAL_YEAR = re.compile(r"\b(?:fiscal(?:\s+year)?|fy)\s?(\d{4})\b")
FISCAL_QUARTER = re.compile(rf"\b(?:q([1-4])|({'|'.join(ORDINALS)})[\s-]quarter)\b")
BARE_YEAR = re.compile(
    r"(?<![$\d.,])\b((?:19|20)\d{2})\b(?!\s?(?:trillion|billion|million)|[.,]\d)"
)
# How many days a period may last to be called by each name.
SPANS = (
    (re.compile(r"\bquarter(?:ly)?\b|\bthree[\s-]months?\b"), "a quarter", (80, 100)),
    (re.compile(r"\b(?:first )?(?:half|six[\s-]months?)\b"), "six months", (170, 195)),
    (re.compile(r"\b(?:first )?nine[\s-]months?\b"), "nine months", (260, 285)),
    (re.compile(r"\b(?:year|annual(?:ly)?|full[\s-]year)\b"), "a year", (350, 380)),
)
# Fiscal labels in SEC company facts belong to the filing, so an older comparative carries
# the wrong ones. A fact filed this soon after its period ended is the filing's own.
MAX_FILING_DELAY_DAYS = 120
UNIT_WORDS = {
    "usd": {"usd", "dollar"},
    "shares": {"share"},
    "usd/shares": {"usd", "dollar", "share", "per"},
    "percent": {"percent"},
}


def fact_wording_problem(
    text: str, record: FactEvidence | CalculationEvidence, company_names: Sequence[str] = ()
) -> str | None:
    """Why a sentence is not a plain statement of one fact, or None if it is."""

    rest = " ".join(text.lower().split())
    names = _metric_names(record)
    for label in filter(None, _labels(record)):
        if label.lower() in rest:
            rest = rest.replace(label.lower(), " ")
            names = [(frozenset(), frozenset())]
            break

    rest, problem = _strip_period(rest, record)
    if problem:
        return problem
    for match in STATED_NUMBER.finditer(rest):
        if not _is_value(match, record.value):
            return f"the sentence also states {match[0].strip()}, which the cited fact does not"
    if ("$" in rest and not record.unit.lower().startswith("usd")) or (
        "%" in rest and record.unit.lower() not in {"percent", "%"}
    ):
        return f"the cited fact is in {record.unit}"

    left = set(words(STATED_NUMBER.sub(" ", rest)))
    negative_words = {"negative", "deficit"} if record.value < 0 else set()
    if record.value < 0:
        names += [
            (name - {"income", "profit", "earning"} | {"loss"}, rest_of_label)
            for name, rest_of_label in names
            if name
        ]
    named = next((item for item in names if item[0] <= left), None)
    if named is None:
        return "the sentence does not name the cited metric"
    name, rest_of_label = named
    if record.value < 0 and not (
        any(match["minus"] for match in STATED_NUMBER.finditer(rest))
        or left & negative_words
        or "loss" in name
    ):
        return "the sentence does not say that the value is negative"
    allowed = (
        NEUTRAL
        | name
        | rest_of_label
        | negative_words
        | UNIT_WORDS.get(record.unit.lower(), set(words(record.unit)))
        | set(words(" ".join(company_names)))
    )
    extra = left - allowed
    if extra:
        return f"the sentence says more than the cited fact: {', '.join(sorted(extra))}"
    return None


def quote_wording_problem(
    text: str, passages: Iterable[str], company_names: Sequence[str] = ()
) -> str | None:
    """Why the words around a real quote are not plain attribution, or None if they are."""

    outside = set(words(QUOTED_TEXT.sub(" ", text)))
    extra = outside - NEUTRAL - ATTRIBUTION - set(words(" ".join(company_names)))
    if extra:
        return f"the sentence adds to the quote: {', '.join(sorted(extra))}"
    sentences = [words(sentence) for passage in passages for sentence in _sentences(passage)]
    for span in QUOTED_TEXT.findall(text):
        quoted = words(span)
        for sentence in sentences:
            start = _find(quoted, sentence)
            if start is None:
                continue
            left_out = set(sentence[:start] + sentence[start + len(quoted) :]) & QUALIFIERS
            if left_out:
                return f"the quote leaves out: {', '.join(sorted(left_out))}"
    return None


def extract_problem(text: str, passage: str) -> str | None:
    """Why a claim is not an extract of the passage, or None if it is.

    Each sentence of the claim has to be a sentence of the passage, or its beginning up
    to a comma or similar break, provided that nothing left out qualifies it.
    """

    sources = [_clauses(sentence) for sentence in _sentences(passage)]
    for sentence in _sentences(text):
        claimed = _content(words(sentence))
        problem: str | None = "no source sentence says this in the same words"
        for clauses in sources:
            for count in range(1, len(clauses) + 1):
                kept = [word for clause in clauses[:count] for word in clause]
                if claimed != kept:
                    continue
                left_out = {word for clause in clauses[count:] for word in clause} & QUALIFIERS
                if not left_out:
                    problem = None
                    break
                problem = f"the claim leaves out: {', '.join(sorted(left_out))}"
            if problem is None:
                break
        if problem:
            return problem
    return None


def states_value(text: str, value: Decimal) -> bool:
    """Whether some number in the sentence equals the value at the precision it is written."""

    return any(_is_value(match, value) for match in STATED_NUMBER.finditer(text))


def _is_value(match: re.Match[str], value: Decimal) -> bool:
    digits = match["digits"].replace(",", "")
    exponent = SCALE_EXPONENTS.get((match["scale"] or "").lower(), 0)
    half_step = Decimal(5).scaleb(exponent - len(digits.partition(".")[2]) - 1)
    error = abs(Decimal(digits).scaleb(exponent) - abs(value))
    sign_flipped = match["minus"] and value > 0
    return error <= min(half_step, abs(value) * MAX_ROUNDING) and not sign_flipped


def _strip_period(text: str, record: FactEvidence | CalculationEvidence) -> tuple[str, str | None]:
    """Remove the period from a sentence, or say why it is not the period of the fact."""

    if isinstance(record, CalculationEvidence):
        return text, None
    dates = {record.period_end, record.period_start}
    has_date = has_year = False
    for match in ISO_DATE.finditer(text):
        has_date = True
        if date(*map(int, match.groups())) not in dates:
            return text, f"{match[0]} is not a date of the cited fact"
    text = ISO_DATE.sub(" ", text)
    for match in WRITTEN_DATE.finditer(text):
        has_date = True
        month, day = MONTHS.index(match[1]) + 1, int(match[2])
        if not any(
            item and (item.month, item.day) == (month, day) and match[3] in {None, str(item.year)}
            for item in dates
        ):
            return text, f"{match[0]} is not a date of the cited fact"
    text = WRITTEN_DATE.sub(" ", text)

    filed = record.source.filed_at
    is_own_period = filed and 0 <= (filed - record.period_end).days <= MAX_FILING_DELAY_DAYS
    for match in FISCAL_YEAR.finditer(text):
        has_year = True
        if not is_own_period or int(match[1]) != record.fiscal_year:
            return text, f"the cited fact is not known to belong to {match[0]}"
    text = FISCAL_YEAR.sub(" ", text)
    for match in FISCAL_QUARTER.finditer(text):
        quarter = match[1] or ORDINALS[match[2]]
        if not is_own_period or record.fiscal_period != f"Q{quarter}":
            return text, f"the cited fact is not known to belong to quarter {quarter}"
    text = FISCAL_QUARTER.sub(" quarter ", text)
    for match in BARE_YEAR.finditer(text):
        has_year = True
        if int(match[1]) != record.period_end.year:
            return text, f"the cited fact does not end in {match[1]}"
    text = BARE_YEAR.sub(" ", text)

    if record.period_start is None:
        return text, None
    days = (record.period_end - record.period_start).days + 1
    named = [(name, limits) for pattern, name, limits in SPANS if pattern.search(text)]
    if not named and has_year and not has_date:
        named = [("a year", SPANS[-1][2])]
    if named and not named[0][1][0] <= days <= named[0][1][1]:
        return text, f"the cited fact covers {days} days, not {named[0][0]}"
    for pattern, _, _ in SPANS:
        text = pattern.sub(" ", text)
    return text, None


def _labels(record: FactEvidence | CalculationEvidence) -> tuple[str | None, ...]:
    if isinstance(record, CalculationEvidence):
        return (record.metric,)
    return (record.label, record.concept)


def _metric_names(
    record: FactEvidence | CalculationEvidence,
) -> list[tuple[frozenset[str], frozenset[str]]]:
    """The words a sentence needs to name a metric, and the rest of its label, which it may add."""

    names = []
    for label in filter(None, _labels(record)):
        spaced = re.sub(r"(?<=[a-z])(?=[A-Z])", " ", re.sub(r"\([^)]*\)", " ", label)).lower()
        head = re.split(r"\b(?:from|attributable|at carrying)\b", spaced)[0]
        name = frozenset(words(head)) - NEUTRAL
        if name:
            names.append((name, frozenset(words(spaced)) - name))
    return names


def _sentences(text: str) -> list[str]:
    return [sentence for sentence in SENTENCE_BREAK.split(text.strip()) if words(sentence)]


def _clauses(sentence: str) -> list[list[str]]:
    clauses = (_content(words(clause)) for clause in CLAUSE_BREAK.split(sentence))
    return [clause for clause in clauses if clause]


def _content(sentence: Sequence[str]) -> list[str]:
    return [word for word in sentence if word not in ARTICLES]


def _find(part: Sequence[str], whole: Sequence[str]) -> int | None:
    positions = range(len(whole) - len(part) + 1)
    return next((i for i in positions if list(whole[i : i + len(part)]) == list(part)), None)
