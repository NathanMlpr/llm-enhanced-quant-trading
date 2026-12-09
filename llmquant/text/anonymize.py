"""Anonymize earnings press releases before sending them to the LLM that scores them.

The goal is to limit look-ahead contamination: a modern LLM knows how these companies' stocks
performed, so we hide who the document is about. Two layers:

- the LLM itself lists, for each document, the names that identify the company: its names,
  brands / products / subsidiaries, people and specific places (``extract_entities`` in
  ``text/scoring.py``, cached in ``data/anonymization.csv``); the code replaces them;
- mechanical rules for what the LLM does not need to see: SEC company name, ticker, web domains,
  e-mails, phone numbers, street addresses, dateline city, any word marked with ® / ™.

Replacements: company -> ``the Company``, ticker -> ``[TICKER]``, brands -> ``[BRAND]``,
people -> ``[PERSON]``, places -> ``[LOCATION]``, domains -> ``[WEBSITE]``, e-mails -> ``[EMAIL]``,
addresses -> ``[ADDRESS]``, phones -> ``[PHONE]``. Numbers and financial wording are never touched.
"""
from __future__ import annotations

import re
from functools import lru_cache

COMPANY = "the Company"
TICKER = "[TICKER]"
WEBSITE = "[WEBSITE]"
EMAIL = "[EMAIL]"
BRAND = "[BRAND]"
LOCATION = "[LOCATION]"
ADDRESS = "[ADDRESS]"
PHONE = "[PHONE]"
PERSON = "[PERSON]"
ENTITY_KINDS = ("company_names", "brands", "people", "places")

# Legal suffixes stripped from SEC names ("APPLE INC", "JPMORGAN CHASE & CO", "MERCK & CO., INC.").
_SUFFIXES = (
    "incorporated", "inc", "corporation", "corp", "company", "co", "holdings", "holding",
    "plc", "ltd", "limited", "llc", "lp", "sa", "ag", "nv", "the",
)
_SUFFIX_RE = re.compile(
    r"(?:[\s,]+(?:%s)\.?)+\s*$" % "|".join(_SUFFIXES), re.IGNORECASE
)
# mots que le llm renvoie parfois et qu'il ne faut jamais masquer
_NEVER = {"company", "the company", "inc", "corporation", "group", "board", "ceo", "cfo", "usa", "u.s.", "us",
          "united states", "america", "europe", "asia", "china", "nasdaq", "nyse", "sec", "gaap", "non-gaap"}

_EXCHANGES = r"(?:NYSE|NASDAQ|Nasdaq|NasdaqGS|Nasdaq\s?GS|NYSE\s?American|Nasdaq\s+Global\s+Select\s+Market|New\s+York\s+Stock\s+Exchange)"
_DOMAIN_RE = re.compile(
    r"(?:https?://)?(?:[a-z0-9-]+\.)+(?:com|net|org|io|xyz|us)\b(?:/[^\s)\]\"'<>]*[^\s)\]\"'<>.,;:])?/?", re.IGNORECASE
)

# --- locations, addresses, phones ----------------------------------------------------------------

_STATE_NAMES = (
    "Alabama|Alaska|Arizona|Arkansas|California|Colorado|Connecticut|Delaware|Florida|Georgia|Hawaii|Idaho|"
    "Illinois|Indiana|Iowa|Kansas|Kentucky|Louisiana|Maine|Maryland|Massachusetts|Michigan|Minnesota|"
    "Mississippi|Missouri|Montana|Nebraska|Nevada|New Hampshire|New Jersey|New Mexico|New York|"
    "North Carolina|North Dakota|Ohio|Oklahoma|Oregon|Pennsylvania|Rhode Island|South Carolina|"
    "South Dakota|Tennessee|Texas|Utah|Vermont|Virginia|Washington|West Virginia|Wisconsin|Wyoming"
)
_STATE_CODES = (
    "AL|AK|AZ|AR|CA|CO|CT|DE|FL|GA|HI|ID|IL|IN|IA|KS|KY|LA|ME|MD|MA|MI|MN|MS|MO|MT|NE|NV|NH|NJ|NM|NY|NC|"
    "ND|OH|OK|OR|PA|RI|SC|SD|TN|TX|UT|VT|VA|WA|WV|WI|WY|DC"
)
_STATE_ABBR = (
    r"Ala|Ariz|Ark|Calif|Colo|Conn|Del|Fla|Ga|Ill|Ind|Kan|Ky|La|Md|Mass|Mich|Minn|Miss|Mo|Mont|Neb|Nev|"
    r"Okla|Ore|Pa|Tenn|Vt|Va|Wash|W\.\s?Va|Wis|Wyo|N\.\s?[HJMYCD]|R\.\s?I|S\.\s?[CD]|D\.\s?C"
)
_STATE = rf"(?:(?i:{_STATE_NAMES})\b|(?:{_STATE_CODES})\b|(?:{_STATE_ABBR})\.)"
_MONTH = (r"(?i:Jan(?:uary|\.)?|Feb(?:ruary|\.)?|Mar(?:ch|\.)?|Apr(?:il|\.)?|May|June?|July?|Aug(?:ust|\.)?|"
          r"Sept(?:ember|\.)?|Sep\.?|Oct(?:ober|\.)?|Nov(?:ember|\.)?|Dec(?:ember|\.)?)")
_DATE = rf"(?:(?i:(?:Mon|Tues|Wednes|Thurs|Fri|Satur|Sun)day),?[ \t]+)?{_MONTH}[ \t]+\d{{1,2}},?[ \t]+\d{{4}}"
_DASH = r"(?:--|[-–—―]{1,2})"
_WIRE = r"(?i:business[ \t]?wire|pr[ \t]?newswire|globe[ \t]?newswire)"
_DATELINE_RE = re.compile(
    rf"^(?P<city>[A-Z][A-Za-z.'’]*(?:[ \t]+[A-Z][A-Za-z.'’]*){{0,3}})"
    rf"(?P<state>,?[ \t]+{_STATE}(?:,?[ \t]+USA)?)?"
    rf"(?P<wire>[ \t]*{_DASH}?[ \t]*\(?{_WIRE}\)?[ \t]*{_DASH}?)?"
    rf"(?:[ \t]*,?[ \t]*{_DASH}?[ \t]*\(?(?P<date>{_DATE})\)?)?"
    rf"(?P<wire2>[ \t]*/{_WIRE}/)?"
    rf"(?P<dash>[ \t]*,?[ \t]*{_DASH}(?=[ \t\"“\w]))?[ \t]*",
    re.MULTILINE,
)
_NOT_CITY = {"Three", "Six", "Nine", "Twelve", "Months", "Ended", "Quarter", "Year", "Fiscal", "Full", "As", "At",
             "On", "For", "In", "The", "Revenue", "Total", "Net", "Dated", "Effective", "Exhibit"}

_STREET_SUFFIX = (r"(?:Boulevard|Blvd|Avenue|Ave|Street|St|Road|Rd|Drive|Dr|Way|Parkway|Pkwy|Place|Plaza|Lane|Ln|"
                  r"Court|Ct|Circle|Highway|Hwy|Loop|Square|Pike|Expressway|Center)\b\.?")
_ZIP = r"\d{5}(?:-\d{4})?\b"
_CITY_ST_ZIP = rf"[A-Z][A-Za-z.]*(?:[ \t]+[A-Z][A-Za-z.]*){{0,2}}[ \t]*[,|][ \t|]*{_STATE}[ \t,|]*{_ZIP}"
_ADDRESS_RE = re.compile(
    rf"(?=[A-Z\d])(?:(?<![\w$.,])(?:\d{{1,5}}[A-Z]?|One|Two|Three)[ \t]+(?:[A-Z][\w.'’&-]*[ \t]+){{1,4}}{_STREET_SUFFIX}"
    rf"(?:,?[ \t]+(?:Suite|Ste\.?|Floor)[ \t]+\w+)?(?:[ \t]*[,|]?[ \t|]*{_CITY_ST_ZIP})?"
    rf"|\d{{1,5}}[ \t]+Avenue[ \t]+of[ \t]+(?:the[ \t]+)?Americas"
    rf"|P\.\s?O\.\s?Box[ \t]+\d+"
    rf"|(?<![\w,])(?<!, ){_CITY_ST_ZIP})"
)
_PHONE_RE = re.compile(
    r"(?<![\w$.,])(?=[+(\d])(?:\+?1[ \t.-]?)?(?:\(\d{3}\)[ \t]?|\d{3}[.-])\d{3}[ \t.-]\d{4}\b"
    r"|(?<![\w$.,])\d{3}[ \t]\d{3}[ \t]\d{4}(?=[ \t]+(?:Telephone|Facsimile|Fax|Phone))"
)


def clean_company_name(name: str) -> str:
    """SEC name -> base name: ``"JPMORGAN CHASE & CO"`` -> ``"JPMORGAN CHASE"``."""
    name = re.sub(r"\s*/[A-Z]{2,}/?\s*$", "", name.strip(), flags=re.IGNORECASE)  # "/DE/", "/NEW/"
    prev = None
    while prev != name:
        prev, name = name, _SUFFIX_RE.sub("", name).strip(" ,.&")
    return re.sub(r"^the\s+", "", name, flags=re.IGNORECASE)


def _name_variants(company_name: str, extra: list[str]) -> list[str]:
    base = clean_company_name(company_name) if company_name else ""
    variants = set(extra)
    variants |= {re.sub(r"[\s\-]+", "", v) for v in extra if " " in v and len(v) >= 8}  # JPMorganChase
    if base:
        variants.add(base)
        no_group = re.sub(r"\s+(?:group|holdings?)$", "", base, flags=re.IGNORECASE)
        if len(no_group) >= 4:
            variants.add(no_group)
    return sorted((v for v in variants if len(v) >= 2), key=len, reverse=True)


def _variant_pattern(variant: str) -> str:
    """Regex for one name: flexible spaces/hyphens, ``&`` <-> ``and``, optional dots."""
    v = re.sub(r"^the\s+", "", variant, flags=re.IGNORECASE)
    tokens = re.split(r"[\s\-‐‑–]+", v)
    parts = []
    for tok in tokens:
        if tok == "&":
            parts.append(r"(?:&|and)")
        else:
            esc = re.escape(tok).replace(r"\.", r"\.?").replace("'", "['’]?")
            parts.append(esc)
    return r"[\s\-‐‑–]+".join(parts)


def _words_re(words: list[str]) -> re.Pattern | None:
    """Whole-word, case-sensitive match of ``words`` (and of their ALL-CAPS form), longest first."""
    if not words:
        return None
    forms = set(words) | {w.upper() for w in words if len(w) >= 4}
    alt = "|".join(re.escape(w).replace("'", "['’]").replace(r"\ ", r"[ \t]+")
                   for w in sorted(forms, key=len, reverse=True))
    return re.compile(rf"(?<![\w\[])(?=[\w])(?:{alt})(?:['’]?s\b)?(?![\w\]])")


def clean_entities(entities: dict | None, text: str = "", ticker: str = "",
                   company_name: str = "") -> dict[str, list[str]]:
    """Entities returned by the LLM, without symbols, generic entries or common words.

    A one-word brand, person or place that also appears in lowercase in the text is a common word
    ("Gain on sale", "always"): it is not replaced on its own, the ® / ™ rule still catches its
    marked uses. Company names are always kept (one-word ones only match their written forms).
    """
    words = re.sub(r"[\w.+-]+@[\w.-]+", " ", _DOMAIN_RE.sub(" ", text))  # sans sites ni e-mails
    out = {}
    for kind in ENTITY_KINDS:
        vals = {re.sub(r"[ \t]?[®™]", "", v).strip() for v in (entities or {}).get(kind) or [] if isinstance(v, str)}
        out[kind] = sorted(
            v for v in vals
            if len(v) >= 2 and v.lower() not in _NEVER and v != ticker and not v.replace(".", "").isdigit()
            and (kind == "company_names" or " " in v or v.lower() == v or not _common(v, words))
        )
    # nom d'un seul mot qui est aussi un mot courant, ex Target, seulement sous ses formes écrites
    names = set(out["company_names"]) | ({clean_company_name(company_name)} if company_name else set())
    out["common_names"] = sorted(v for v in names if v and " " not in v and _common(v, words))
    return out


def _common(word: str, text: str) -> bool:
    return bool(re.search(rf"(?<![\w-]){re.escape(word.lower())}s?(?![\w-])", text))


class _Patterns:
    """Compiled regexes for one document (ticker, SEC name, entities found by the LLM)."""

    def __init__(self, ticker: str, company_name: str, entities: tuple) -> None:
        ent = dict(entities)
        variants = _name_variants(company_name, list(ent.get("company_names", ())))
        self.name_literals = {v.lower() for v in variants}
        common = set(ent.get("common_names", ()))

        def _pat(v: str) -> str:
            if v not in common:
                return _variant_pattern(v)
            forms = {v, v.upper(), v[0].upper() + v[1:].lower()} - {ticker}
            return "(?-i:" + "|".join(re.escape(f) for f in forms) + ")"

        names = "|".join(_pat(v) for v in variants if v != ticker) or r"(?!x)x"
        suffix = r"(?:,?\s+(?:&\s+)?(?-i:Inc|INC|Incorporated|INCORPORATED|Corp|CORP|Corporation|CORPORATION|Company|COMPANY|Co|CO|plc|PLC|Holdings|HOLDINGS)\b\.?)*"
        self.name_re = re.compile(
            rf"(?<![\w&@#\[])(?:the\s+)?(?:{names}){suffix}(?P<poss>['’]s\b)?(?![\w&\]])",
            re.IGNORECASE,
        )
        brands = list(ent.get("brands", ()))
        # une marque qui contient le nom (Intel Core, Disney+) est remplacée avant le nom
        self.pre_brand_re = _words_re([b for b in brands if self.name_re.search(b)])
        self.brand_re = _words_re([b for b in brands if not self.name_re.search(b)])
        self.people_re = _words_re(list(ent.get("people", ())))
        self.place_re = _words_re(list(ent.get("places", ())))

        tk = re.escape(ticker)
        alts = [
            rf"(?P<pre>(?:{_EXCHANGES}|Category)\s*:\s*|ticker symbol\s+[\"“]?){tk}\b",
            rf"(?<=\(){tk}(?=\))",
            rf"(?<![\w-]){tk}(?=-IR\b)",
        ]
        if len(ticker) >= 3:  # un ticker d'une ou deux lettres n'est remplacé qu'en contexte boursier
            alts.append(rf"(?<![\w$.\[]){tk}(?![\w])")
        self.ticker_re = re.compile("|".join(alts))
        # morceaux de nom de domaine, ex jpmorganchase pour www.jpmorganchase.com
        stems = {re.sub(r"[^a-z]", "", v.lower()) for v in variants}
        stems |= {re.sub(r"[^a-z]", "", v.split()[0].lower()) for v in variants if " " in v}  # sherwin.com
        self.stems = sorted({s for s in stems if len(s) >= 4} | ({ticker.lower()} if len(ticker) >= 3 else set()))
        # handles et mots composés, ex @UnitedHealthGrp ou AmazonNews
        compact = sorted({re.sub(r"[\s\-.&']", "", v) for v in variants if len(v) >= 4}, key=len, reverse=True)
        alt = "|".join(re.escape(c) for c in compact) or r"(?!x)x"
        self.compound_re = re.compile(rf"(?<=[@/#])(?i:{alt})\w*|(?<![\w@/#])(?i:{alt})(?=[A-Z0-9_])\w+")


@lru_cache(maxsize=64)
def _compiled(ticker: str, company_name: str, entities: tuple) -> _Patterns:
    return _Patterns(ticker, company_name, entities)


def _sentence_start(text: str, pos: int) -> bool:
    before = text[:pos].rstrip(" \t\"'“(")
    return not before or before[-1] in ".!?:;\n•" or before.endswith("--")


def _dateline(m: re.Match) -> str:
    city, state, wire, date, dash = (m.group(k) for k in ("city", "state", "wire", "date", "dash"))
    wire = wire or m.group("wire2")
    if not (wire or (dash and (state or date))):
        return m.group(0)
    if set(city.replace(".", "").split()) & _NOT_CITY:
        return m.group(0)
    return f"{LOCATION}, {date} -- " if date else f"{LOCATION} -- "


_TRADEMARK_NOTICE_RE = re.compile(
    r"(?<![^.\n])[^.\n]*?\b(?:are|is|as)[ \t]+(?:registered[ \t]+)?trademarks?\b[^\n]*?(?:\.(?=\s|$)|$)",
    re.MULTILINE,
)
_TM_TOK = r"(?:[A-Za-z][\w'’+-]*[A-Z0-9][\w'’+-]*|[A-Z][\w'’+-]*)"
_TM_RE = re.compile(rf"(?<![\w\[])(?=[A-Za-z])(?:{_TM_TOK}[ \t]+){{0,2}}{_TM_TOK}[ \t]?[®™]")
_TM_STOP = {"The", "the", "New", "Record", "For", "Introduced", "Unveiled", "Approves", "Launches", "Announces",
            "Commission", "Release", "Press", "Includes", "Gen", "Trademark", "Company", "Elects", "Best", "Our",
            "and", "of", "with", "from", "on", "in", "to", "Of", "And"}


def _trademark(m: re.Match) -> str:
    toks = m.group(0).rstrip("®™ \t").split()
    keep = []
    while toks and (toks[0] in _TM_STOP or toks[0][0].isdigit()):
        keep.append(toks.pop(0))
    if not toks or toks[-1] in _TM_STOP or "[" in toks[-1]:
        return m.group(0)
    return " ".join([*keep, BRAND])


def anonymize(text: str, ticker: str, company_name: str, entities: dict | None = None) -> str:
    """Replace the company's identifiers in ``text``.

    ``entities``: names found by the LLM, ``{"company_names": [...], "brands": [...], "people": [...],
    "places": [...]}``; without it only the mechanical rules apply.
    """
    if not text:
        return text
    ticker = ticker.upper()
    ent = clean_entities(entities, text, ticker, company_name or "")
    p = _compiled(ticker, company_name or "", tuple((k, tuple(v)) for k, v in ent.items()))

    def _domain(m: re.Match) -> str:
        s = m.group(0)
        if s.lower() in p.name_literals:  # "Amazon.com" used as a name: handled below
            return s
        host, _, path = re.sub(r"^https?://", "", s.lower()).partition("/")
        host, path = host.replace("-", ""), re.sub(r"[^a-z]", "", path)
        hit = any(st in host or (len(st) >= 5 and st in path) for st in p.stems)
        return WEBSITE if hit else s

    text = re.sub(r"[\w.+-]+@[\w-]+(?:\.[\w-]+)*\.[a-z]{2,}\b", EMAIL, text, flags=re.IGNORECASE)
    text = _DOMAIN_RE.sub(_domain, text)
    text = _TRADEMARK_NOTICE_RE.sub("", text)
    text = _PHONE_RE.sub(PHONE, text)
    text = _ADDRESS_RE.sub(ADDRESS, text)
    text = _DATELINE_RE.sub(_dateline, text)
    if p.people_re is not None:
        text = p.people_re.sub(PERSON, text)
    if p.place_re is not None:
        text = p.place_re.sub(LOCATION, text)
    if p.pre_brand_re is not None:
        text = p.pre_brand_re.sub(BRAND, text)

    def _name(m: re.Match) -> str:
        rep = COMPANY + ("'s" if m.group("poss") else "")
        return rep[0].upper() + rep[1:] if _sentence_start(m.string, m.start()) else rep

    text = p.name_re.sub(_name, text)
    text = p.compound_re.sub(BRAND, text)
    if p.brand_re is not None:
        text = p.brand_re.sub(BRAND, text)
    if "®" in text or "™" in text:
        text = "\n".join(_TM_RE.sub(_trademark, ln) if ("®" in ln or "™" in ln) else ln for ln in text.split("\n"))
        text = re.sub(r"[ \t]?[®™]", "", text)
    return p.ticker_re.sub(lambda m: (m.group("pre") or "") + TICKER, text)
