# ruff: noqa: E501
"""Parse, clean, and format text descriptions and actions for unreferenced gifts and pre-existing scene
items in plain I2V segments."""

from __future__ import annotations

import json
import re
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass

_SENTENCE = re.compile(r"(?<=[.!?。！？])\s+")
_IMPERATIVE_FIRST_WORDS = frozenset(
    """place put hold take use lift pick bring raise wear open look widen beam smile tilt show give hand carry
    grab grasp clutch press twist unwrap eat bite drink inhale lower turn wave nod shake make form be let keep
    try set pour offer present then and while after before also gently slowly softly""".split()
)
_PHOTO_NOTE = re.compile(
    r"\b(?:studio\s+product\s+(?:shot|photo(?:graph)?(?:y)?)|product\s+(?:shot|photo(?:graph)?(?:y)?)|"
    r"(?:plain\s+)?white\s+background|matching\s+the\s+reference\s+(?:picture|image|photo)|"
    r"(?:reference|product)\s+(?:picture|image|photo))\b",
    re.IGNORECASE,
)
_MIN_DESCRIPTION_CHARS = 30
_MIN_INTENT_CHARS = 50
_MISSING_STOP = re.compile(r"(?<=[a-z])\s+(?=(?:A|An|The)\s+[a-z])")


@dataclass(frozen=True)
class DescribedRequest:
    action: str
    description: str
    action_en: str = ""


def _first_word(sentence: str) -> str:
    match = re.match(r"\W*([A-Za-z']+)", sentence)
    return match.group(1).lower() if match else ""


def clean_description(text: str) -> str:
    """The object's own appearance, without notes about how the reference photo was taken."""

    kept = []
    for sentence in _SENTENCE.split(" ".join(str(text or "").split())):
        sentence = sentence.strip()
        if not sentence:
            continue
        if _PHOTO_NOTE.search(sentence):
            trimmed = re.sub(
                r"\s*,?\s*\bmatching\s+the\s+reference\s+(?:picture|image|photo)\b", "", sentence
            )  # noqa: E501
            if _PHOTO_NOTE.search(trimmed) or len(trimmed) < 12:
                continue
            sentence = trimmed
        kept.append(sentence)
    return " ".join(kept).strip()


def _split_english_request(text: str) -> DescribedRequest | None:
    """Split an English request into imperative action sentences and a subsequent article- or
    adjective-led object description sentence, or return None."""

    source = " ".join(str(text or "").split())
    if not source:
        return None
    if _first_word(source) in _VERBS:
        source = _MISSING_STOP.sub(". ", source)
    sentences = _SENTENCE.split(source)
    if len(sentences) < 2 or _first_word(sentences[0]) not in _VERBS:
        return None
    for index in range(1, len(sentences)):
        sentence = sentences[index]
        word = _first_word(sentence)
        if word and word not in _VERBS and len(sentence) >= _MIN_DESCRIPTION_CHARS:
            action = " ".join(sentences[:index]).strip()
            description = clean_description(" ".join(sentences[index:]))
            if description:
                return DescribedRequest(action=action, description=description)
            return None
    return None


_GIVING_CUE = re.compile(
    r"\b(?:give|gives|gift|hand|hands|hold|holds|take|takes|present|receive|receives|"
    r"here\s+is|here's)\b",
    re.IGNORECASE,
)
_INTENT_PROMPT = """Read one user request to an avatar video model. It may contain (a) an ACTION the character performs with an object (give, take, hold, wear, eat, show, etc.) and (b) a written DESCRIPTION of the object's appearance (color, material, shape, details), in any language or order.

Return one JSON object only:
{"has_object_description": true|false, "action": "...", "description": "...", "description_en": "...", "action_en": "..."}

- `has_object_description`: `true` only if the request explicitly describes the object's visual appearance; `false` if it merely names the object (e.g., "give me a croissant").
- `action` and `description`: exact substrings copied character-for-character from the request in its original language. `description` must contain only the object's appearance, never the action.
- `description_en`: English translation of `description` preserving all visual details (colors, materials, counts, shapes, text), or the exact text if already in English.
- `action_en`: the action as one short English sentence."""
_INTENT_EXECUTOR = ThreadPoolExecutor(max_workers=4, thread_name_prefix="described-item")


def _squash(text: str) -> str:
    return re.sub(r"\s+", "", str(text or ""))


def split_described_request_llm(
    text: str, chat_client, *, timeout_seconds: float = 3.0
) -> DescribedRequest | None:
    """Intent recognition for what the rules do not read. The answer is only used when the description it
    names is a stretch of the request itself, so the model cannot invent an appearance."""

    source = " ".join(str(text or "").split())
    messages = [
        {"role": "system", "content": _INTENT_PROMPT},
        {"role": "user", "content": f"Request:\n{source}"},
    ]

    def call() -> str:
        content, _usage, _rid = chat_client(messages, max_tokens=700)
        return content

    try:
        content = _INTENT_EXECUTOR.submit(call).result(timeout=timeout_seconds)
        data = json.loads(content[content.index("{") : content.rindex("}") + 1])
    except Exception:  # noqa: BLE001 - a slow or malformed answer is the same as no answer
        return None
    if not isinstance(data, dict) or data.get("has_object_description") is not True:
        return None
    description = " ".join(str(data.get("description") or "").split())
    english = " ".join(str(data.get("description_en") or "").split())
    if len(_squash(description)) < _MIN_DESCRIPTION_CHARS or _squash(description) not in _squash(
        source
    ):
        return None
    if len(english) < _MIN_DESCRIPTION_CHARS:
        return None
    action = " ".join(str(data.get("action") or "").split())
    if not action or _squash(action) not in _squash(source):
        action = " ".join(
            (source.replace(description, " ") if description in source else source).split()
        ).strip(" \t,.;:!?\"'“”()")
    if not action:
        return None
    action_en = " ".join(str(data.get("action_en") or "").split())
    return DescribedRequest(
        action=action,
        description=clean_description(english),
        action_en=action_en,
    )


def split_described_request(
    text: str, *, chat_client=None, timeout_seconds: float = 3.0
) -> DescribedRequest | None:
    """Split a request in any language into its action and object description using rule-based matching
    first, falling back to `chat_client` for longer give/hold requests when provided."""

    source = " ".join(str(text or "").split())
    if not source:
        return None
    found = _split_english_request(source)
    if found is not None:
        return found
    if chat_client is not None and len(source) >= _MIN_INTENT_CHARS and _GIVING_CUE.search(source):
        return split_described_request_llm(source, chat_client, timeout_seconds=timeout_seconds)
    return None


_VERB_3RD = {
    "place": "places",
    "put": "puts",
    "hold": "holds",
    "take": "takes",
    "use": "uses",
    "lift": "lifts",  # noqa: E501
    "pick": "picks",
    "bring": "brings",
    "raise": "raises",
    "wear": "wears",
    "open": "opens",
    "look": "looks",  # noqa: E501
    "widen": "widens",
    "beam": "beams",
    "smile": "smiles",
    "tilt": "tilts",
    "show": "shows",
    "give": "gives",  # noqa: E501
    "carry": "carries",
    "grab": "grabs",
    "grasp": "grasps",
    "press": "presses",
    "twist": "twists",
    "unwrap": "unwraps",
    "eat": "eats",
    "bite": "bites",
    "drink": "drinks",
    "inhale": "inhales",
    "lower": "lowers",
    "turn": "turns",
    "wave": "waves",
    "nod": "nods",
    "shake": "shakes",
    "make": "makes",  # noqa: E501
    "form": "forms",
    "be": "is",
    "let": "lets",
    "keep": "keeps",
    "try": "tries",
    "set": "sets",
    "pour": "pours",  # noqa: E501
    "offer": "offers",
    "present": "presents",
    "pause": "pauses",
    "finish": "finishes",
    "chew": "chews",  # noqa: E501
    "brighten": "brightens",
    "unzip": "unzips",
    "hug": "hugs",
    "cradle": "cradles",
    "stroke": "strokes",  # noqa: E501
}
_VERBS = _IMPERATIVE_FIRST_WORDS | frozenset(_VERB_3RD)
_JOINERS = frozenset({"and", "then", "also", "while", "before", "after"})


def _conjugate_following(text: str) -> str:
    """Verbs that follow a comma, "and" or "then" in an imperative list take the third person too."""  # noqa: E501

    out, last_sep = [], True
    previous = ""
    for part in re.split(r"(\W+)", text):
        if not part:
            continue
        if re.fullmatch(r"\W+", part):
            last_sep = last_sep or "," in part or ";" in part
            out.append(part)
            continue
        word = part.lower()
        if (last_sep or previous in _JOINERS) and word in _VERB_3RD and word != "be":
            out.append(_VERB_3RD[word])
        else:
            out.append(part)
        last_sep = False
        previous = word if word in _JOINERS else ""
    return "".join(out)


def third_person(action: str, *, possessive: str = "her", subject: str = "<Subject1>") -> str:
    """Convert user imperative clauses into a third-person action string when the Performance stage
    returns nothing for a required action."""

    clauses = [
        part.strip()
        for part in re.split(r"(?<=[.;])\s+|;\s*", " ".join(str(action or "").split()))
        if part.strip()
    ]  # noqa: E501
    out = []
    for clause in clauses:
        clause = clause.rstrip(".;")
        match = re.match(r"([A-Za-z]+)\b(.*)", clause)
        if not match:
            continue
        verb = match.group(1).lower()
        rest = match.group(2)
        rest = re.sub(r"\bthe character's\b", possessive, rest, flags=re.IGNORECASE)
        rest = re.sub(
            r"\bthe character\b", "her" if possessive == "her" else "him", rest, flags=re.IGNORECASE
        )  # noqa: E501
        rest = re.sub(r"\bof the character\b", f"of {possessive}", rest)
        rest = _conjugate_following(rest)
        conjugated = _VERB_3RD.get(verb)
        if conjugated is None:
            out.append(clause[0].lower() + clause[1:])
            continue
        out.append(f"{conjugated}{rest}")
    if not out:
        return ""
    first, *others = out
    if first.startswith(("then ", "and ")):
        first = first.split(" ", 1)[1]
    sentence = f"{subject} {first}"
    if others:
        sentence += "; " + "; ".join(
            f"then {o}" if not o.startswith(("then ", "and ")) else o for o in others
        )  # noqa: E501
    return sentence.rstrip(".") + "."


_SURFACE_NOUN = re.compile(
    r"\b(?:countertop|counter|desk|table|shelf|sofa|couch|armchair|bench|step|steps|ledge|windowsill|nightstand)\b",
    re.IGNORECASE,
)
_PLACEMENT_VERB = re.compile(
    r"\b(?P<verb>floats?|hovers?|hangs?|rests?|sits?|lies|lays?|stands?|is\s+placed|is\s+set|sat|is\s+resting|"
    r"are\s+floating|are\s+resting)\b\s*(?P<rest>.*)$",
    re.IGNORECASE,
)
_SIDE_RE = re.compile(
    r"\b(?:to|on|at)\s+(?:the\s+)?(?:far\s+)?(?P<a>left|right)\b|\b(?P<b>left|right)(?:[- ]hand)?\s+side\b",  # noqa: E501
    re.IGNORECASE,
)
_ARTICLES = frozenset({"a", "an", "the", "one", "some", "pair", "of", "set"})
_NP_STOP = frozenset(
    {
        "and",
        "with",
        "on",
        "in",
        "at",
        "to",
        "by",
        "near",
        "next",
        "above",
        "beside",
        "from",
        "that",
        "which",
        "is",
        "are",  # noqa: E501
        "sits",
        "rests",
        "floats",
        "hangs",
        "lies",
        "stands",
        "holds",
        "has",
        "features",
        "contains",
        "where",
        "while",
    }  # noqa: E501
)
HOLDABLE_NOUNS = (
    "mug",
    "cup",
    "bottle",
    "book",
    "phone",
    "smartphone",
    "tablet",
    "laptop",
    "camera",
    "bag",
    "handbag",  # noqa: E501
    "backpack",
    "umbrella",
    "bouquet",
    "flower",
    "vase",
    "guitar",
    "ukulele",
    "ball",
    "toy",
    "plush",
    "teddy",  # noqa: E501
    "leash",
    "towel",
    "basket",
    "tray",
    "plate",
    "bowl",
    "pen",
    "notebook",
    "remote",
    "apple",
    "orange",
    "banana",  # noqa: E501
    "sandwich",
    "candle",
    "lamp",
    "clock",
    "kettle",
    "thermos",
    "pot",
    "pan",
    "skillet",
    "helmet",
)
_PLURAL_ONLY = frozenset({"headphones", "earphones", "glasses", "sunglasses", "gloves", "earbuds"})
_HOLDABLE_RE = re.compile(
    r"\b("
    + "|".join(sorted(HOLDABLE_NOUNS, key=len, reverse=True))
    + r")s?\b(?!-|\s+(?:and|or)\s+(?:black|white|blue|red|green|gray|grey|yellow)|\s+(?:livery|colou?r))",  # noqa: E501
    re.IGNORECASE,
)
_WEAR_EN = re.compile(r"\b(?:put\s+on|wear|don|slip\s+on)\b", re.IGNORECASE)
_REMOVE_EN = re.compile(r"\b(?:take\s+off|remove|doff)\b", re.IGNORECASE)
_TAKE_EN = re.compile(r"\b(?:pick\s+up|grab|hold|take|drink|read|lift)\b", re.IGNORECASE)


@dataclass(frozen=True)
class SceneItem:
    sentence: str
    noun: str
    phrase: str
    kind: str
    where: str
    side: str


@dataclass(frozen=True)
class ItemIntent:
    action: str
    noun: str
    kind: str


def split_sentences(text: str) -> list[str]:
    return [
        part.strip() for part in _SENTENCE.split(" ".join(str(text or "").split())) if part.strip()
    ]  # noqa: E501


def wearable_kind(sentence: str) -> tuple[str, str]:
    from .accessories import _ACCESSORY_TERMS, _GARMENT_KINDS

    for kind, (_label, pattern) in _ACCESSORY_TERMS.items():
        if kind in _GARMENT_KINDS or kind in {"bag", "badge", "belt"}:
            continue
        match = re.search(pattern, sentence, flags=re.IGNORECASE)
        if match is not None:
            return kind, match.group(0)
    return "", ""


def _noun_phrase_before(sentence: str, noun_match: re.Match[str]) -> str:
    """Adjectives and noun: "A pair of white over-ear headphones" -> "white over-ear headphones"."""

    head = sentence[: noun_match.end()]
    words = re.findall(r"[A-Za-z][A-Za-z'-]*|,", head)
    kept: list[str] = []
    for word in reversed(words):
        lower = word.lower()
        if word == ",":
            break
        if lower in _NP_STOP or (lower in _ARTICLES and lower not in {"pair", "set"}):
            break
        kept.append(word)
        if len(kept) >= 5:
            break
    kept.reverse()
    while kept and kept[0].lower() in {"pair", "set", "of"}:
        kept.pop(0)
    return " ".join(kept)


def _side_of(sentence: str) -> str:
    match = _SIDE_RE.search(sentence)
    if match is None:
        return ""
    return (match.group("a") or match.group("b") or "").lower()


_STACK = re.compile(r"\b(?:stack|pile|rows?|collection)\s+of\s+[^,.;]+", re.IGNORECASE)
_LIST_HEAD = re.compile(
    r"^(?P<head>.*?)\b(?:holds?|has|features|displays|contains|shows)\s+(?P<body>.+?)[.!?]?$",
    re.IGNORECASE,
)  # noqa: E501


def scene_items(environment: str) -> list[SceneItem]:
    """Every object the Environment places somewhere: wearables from the accessory table, holdables by noun."""  # noqa: E501

    items: list[SceneItem] = []
    for sentence in split_sentences(environment):
        searchable = _STACK.sub("", sentence)
        kind, matched = wearable_kind(searchable)
        side = _side_of(sentence)
        if kind:
            noun_match = re.search(re.escape(matched), searchable, re.IGNORECASE)
            placement = _PLACEMENT_VERB.search(searchable)
            where = ""
            if placement is not None:
                verb = placement.group("verb").lower().split()[0]
                rest = placement.group("rest").rstrip(".")
                verb_ing = {
                    "floats": "floating",
                    "float": "floating",
                    "hovers": "hovering",
                    "hangs": "hanging",  # noqa: E501
                    "rests": "resting",
                    "sits": "sitting",
                    "lies": "lying",
                    "lays": "lying",
                    "stands": "standing",
                }.get(verb, "")
                where = f"{verb_ing} {rest}".strip() if verb_ing else ""
            items.append(
                SceneItem(
                    sentence,
                    matched.lower(),
                    _noun_phrase_before(searchable, noun_match),
                    kind,
                    where,
                    side,
                )
            )  # noqa: E501
            continue
        listed = _LIST_HEAD.match(searchable)
        surface = ""
        if listed is not None:
            head_surface = _SURFACE_NOUN.search(listed.group("head"))
            if head_surface is not None:
                surface = (
                    f"resting on the {_noun_phrase_before(listed.group('head'), head_surface)}"  # noqa: E501
                )
        for match in _HOLDABLE_RE.finditer(searchable):
            phrase = _noun_phrase_before(searchable, match)
            placement = _PLACEMENT_VERB.search(searchable[match.end() :])
            where = surface
            if not where and placement is not None:
                verb = placement.group("verb").lower().split()[0]
                where = {
                    "sits": "sitting",
                    "rests": "resting",
                    "lies": "lying",
                    "stands": "standing",
                    "hangs": "hanging",
                }.get(verb, "")  # noqa: E501
                where = f"{where} {placement.group('rest').rstrip('.')}".strip() if where else ""
            items.append(SceneItem(sentence, match.group(1).lower(), phrase, "", where, side))
        for phrase_hit in re.finditer(
            r"\b(?:drinking|wine|water)\s+glass\b|\bglass\s+cup\b", searchable, re.IGNORECASE
        ):  # noqa: E501
            glass = re.compile("glass", re.IGNORECASE).search(searchable, phrase_hit.start())
            if glass is None:
                continue
            placement = _PLACEMENT_VERB.search(searchable[glass.end() :])
            where = (
                f"{'sitting' if placement and 'sit' in placement.group('verb').lower() else 'resting'} {placement.group('rest').rstrip('.')}".strip()
                if placement
                else surface
            )  # noqa: E501
            items.append(
                SceneItem(
                    sentence, "glass", _noun_phrase_before(searchable, glass), "", where, side
                )
            )  # noqa: E501
    return items


def parse_item_intent(user_text: str) -> ItemIntent | None:
    """What the user asks to do with a named object: wear / remove / take / put down."""

    text = str(user_text or "")
    match = re.search(
        r"\b(headphones?|earphones?|headset|hat|cap|glasses|sunglasses|scarf|mask|gloves?)\b",
        text,
        re.IGNORECASE,
    )
    noun = match.group(1).lower() if match else ""
    if not noun:
        holdable = _HOLDABLE_RE.search(text)
        noun = holdable.group(1).lower() if holdable else ""
    if not noun:
        return None
    from .accessories import _ACCESSORY_TERMS, _GARMENT_KINDS

    kind = ""
    for k, (_label, pattern) in _ACCESSORY_TERMS.items():
        if k not in _GARMENT_KINDS and re.search(pattern, noun, flags=re.IGNORECASE):
            kind = k
            break
    if _REMOVE_EN.search(text):
        return ItemIntent("remove", noun, kind)
    if _WEAR_EN.search(text):
        return ItemIntent("wear", noun, kind)
    if re.search(r"\b(?:put|place|set)\b[^.]{0,20}\b(?:down|back)\b", text, re.IGNORECASE):
        return ItemIntent("put", noun, kind)
    if _TAKE_EN.search(text):
        return ItemIntent("take", noun, kind)
    return None


_SYNONYMS = {
    "headphones": {"headphones", "headphone", "earphones", "earphone", "headset", "earbuds"},
    "headphone": {"headphones", "headphone", "earphones", "earphone", "headset", "earbuds"},
    "earphones": {"headphones", "headphone", "earphones", "earphone", "headset", "earbuds"},
    "glasses": {"glasses", "sunglasses", "eyeglasses", "spectacles"},
    "sunglasses": {"glasses", "sunglasses", "eyeglasses", "spectacles"},
    "hat": {"hat", "cap"},
    "cup": {"cup", "mug", "glass"},
    "mug": {"cup", "mug"},
    "glass": {"glass", "cup"},
    "phone": {"phone", "smartphone"},
    "backpack": {"bag", "handbag", "backpack"},
}


def noun_pattern(noun: str) -> re.Pattern[str]:
    """Every word the stages may use for the same object: headphones / earphone / headset ..."""

    words = set(_SYNONYMS.get(noun, set())) | {noun, noun.rstrip("s")}
    return re.compile(
        r"\b(?:"
        + "|".join(re.escape(w) for w in sorted(words, key=len, reverse=True) if w)
        + r")s?\b",  # noqa: E501
        re.IGNORECASE,
    )


def find_scene_item(environment: str, intent: ItemIntent) -> SceneItem | None:
    wanted = _SYNONYMS.get(intent.noun, {intent.noun, intent.noun.rstrip("s")})
    for item in scene_items(environment):
        if item.noun.lower() in wanted or item.noun.lower().rstrip("s") in wanted:
            return item
    return None


_WEARABLE_TEMPLATES = {
    "headphones": {
        "wear": "{S} reaches out with both hands to {obj}{where}, takes hold of its headband and lifts it away from where it was, brings it up over {poss} head and lowers the ear cups over {poss} ears so that it rests on {poss} head, then lets go. {Obj} is the same single {noun} all the way; the place it was taken from is empty afterwards and no second {noun} appears.",  # noqa: E501
        "remove": "{S} raises both hands to the ear cups of {obj} on {poss} head, lifts it off over {poss} head and sets it down {dest}, then lowers {poss} hands. {Obj} is the same single {noun} all the way and rests {dest} afterwards.",  # noqa: E501
    },
    "headwear": {
        "wear": "{S} reaches out with both hands to {obj}{where}, lifts it away from where it was and sets it on top of {poss} head, then lets go. {Obj} is the same single {noun} all the way and the place it was taken from is empty afterwards.",  # noqa: E501
        "remove": "{S} lifts {obj} off {poss} head with both hands and sets it down {dest}, then lowers {poss} hands.",  # noqa: E501
    },
    "eyewear": {
        "wear": "{S} reaches out to {obj}{where}, lifts it away from where it was and puts it on, settling it on {poss} nose and ears. {Obj} is the same single {noun} all the way and the place it was taken from is empty afterwards.",  # noqa: E501
        "remove": "{S} lifts {obj} off {poss} face with one hand and sets it down {dest}, then lowers {poss} hand.",  # noqa: E501
    },
    "scarf": {
        "wear": "{S} takes {obj}{where} in both hands and wraps it once around {poss} neck, settling the ends on {poss} chest.",  # noqa: E501
        "remove": "{S} unwraps {obj} from {poss} neck with both hands and sets it down {dest}.",
    },
}


def pick_surface(environment: str) -> str:
    """ "on the white countertop" -- a flat surface the Environment itself names."""

    candidates = []
    for sentence in split_sentences(environment):
        for match in _SURFACE_NOUN.finditer(sentence):
            phrase = _noun_phrase_before(sentence, match)
            if phrase:
                candidates.append(phrase)
    for phrase in candidates:
        if not re.search(r"sofa|couch|armchair", phrase, re.IGNORECASE):
            return f"on the {phrase}"
    return f"on the {candidates[0]}" if candidates else "on the nearest flat surface beside her"


def _where_phrase(item: SceneItem) -> str:
    if item.side and item.where:
        return f", {item.where} on the {item.side} side of the frame"
    if item.where:
        return f", {item.where}"
    if item.side:
        return f" on the {item.side} side of the frame"
    return ""


def _unit(noun: str) -> str:
    return f"pair of {noun}" if noun.lower() in _PLURAL_ONLY else noun


def wearable_sentence(
    kind: str,
    action: str,
    item: SceneItem,
    *,
    subject: str,
    possessive: str,
    obj: str,  # noqa: E501
    dest: str = "",
) -> str:
    template = _WEARABLE_TEMPLATES.get(kind, {}).get(action)
    if template is None:
        return ""
    return template.format(
        S=subject,
        obj=obj,
        Obj=obj if obj.startswith("<") else obj[0].upper() + obj[1:],
        poss=possessive,  # noqa: E501
        where=_where_phrase(item),
        noun=_unit(item.noun),
        dest=dest or "on the nearest flat surface beside her",  # noqa: E501
    )


def gift_phrase(description: str) -> str:
    """ "Dark purple classic Halloween witch hat. Soft plush ..." -> "dark purple classic Halloween witch hat"."""

    first = re.split(r"(?<=[.!?])\s", " ".join(str(description or "").split()), maxsplit=1)[
        0
    ].rstrip(".")
    first = re.sub(r"^(?:an?|the)\s+", "", first, flags=re.IGNORECASE).split(";")[0].strip()
    first = re.split(
        r"\b(?:with|that|which|features?|has|have|wrapped|overflowing)\b|,", first, maxsplit=1
    )[0].strip()
    words = first.split()
    if len(words) > 10:
        first = " ".join(words[:10])
    return first[:1].lower() + first[1:] if first else ""


def item_appearance(item: SceneItem) -> str:
    """The Environment's own words for the object: "White over-ear headphones." """

    phrase = item.phrase or item.noun
    if not item.kind:
        phrase = _singular_phrase(phrase, item.noun)
    return phrase[0].upper() + phrase[1:] + "."


def _singular_phrase(phrase: str, noun: str) -> str:
    """ "copper pots" -> "copper pot": one of the listed objects is what she takes."""

    words = phrase.split()
    if (
        words
        and words[-1].lower().rstrip("s") == noun.lower().rstrip("s")
        and words[-1].lower().endswith("s")
    ):  # noqa: E501
        words[-1] = words[-1][:-1]
    return " ".join(words)


def requested_colour(text: str) -> str:
    """The colour the user put in front of the object, as an English word, else ``""``."""

    found = re.search(
        r"\b(black|white|red|blue|green|yellow|pink|purple|gr[ae]y|silver|gold|orange|brown)\b",
        str(text or ""),
        re.IGNORECASE,
    )  # noqa: E501
    return found.group(1).lower() if found else ""


def default_wearable(noun: str, colour: str = "") -> str:
    """Describe a requested wearable using only user-supplied details (e.g., "a red scarf", "headphones")."""

    noun = str(noun or "").strip().lower()
    if not noun:
        return ""
    phrase = f"{colour} {noun}" if colour else noun
    if noun.endswith("s"):
        return phrase
    return f"{'an' if phrase[0] in 'aeiou' else 'a'} {phrase}"


def _split_list_items(body: str) -> list[str]:
    return [part.strip() for part in re.split(r",\s*(?:and\s+)?|\s+and\s+", body) if part.strip()]


def scrub_object(environment: str, noun: str) -> str:
    """Remove sentences or list items describing a specific object that has left the environment."""

    wanted = {noun.lower(), noun.lower().rstrip("s")}
    pattern = re.compile(
        r"\b(?:" + "|".join(re.escape(w) for w in wanted if w) + r")s?\b", re.IGNORECASE
    )  # noqa: E501
    out: list[str] = []
    for sentence in split_sentences(environment):
        if not pattern.search(sentence):
            out.append(sentence)
            continue
        match = re.match(
            r"^(?P<head>.*?\b(?:holds?|has|features|displays|contains|with|shows)\s+)(?P<body>.+?)(?P<end>[.!?])?$",
            sentence,
        )  # noqa: E501
        if match:
            items = _split_list_items(match.group("body"))
            kept = [
                i
                for i in items
                if not (
                    pattern.search(i)
                    and not re.search(r"\b(?:stack|pile|rows?)\s+of\b", i, re.IGNORECASE)
                )
            ]  # noqa: E501
            if len(kept) == len(items):
                out.append(sentence)
            elif kept:
                body = (
                    kept[0]
                    if len(kept) == 1
                    else (
                        " and ".join(kept)
                        if len(kept) == 2
                        else ", ".join(kept[:-1]) + ", and " + kept[-1]
                    )
                )  # noqa: E501
                out.append(f"{match.group('head')}{body}{match.group('end') or '.'}")
            continue
    return " ".join(out)


def environment_for_accessory_state(
    environment: str, states: dict[str, bool], baseline_environment: str = ""
) -> str:  # noqa: E501
    """Worn objects leave the scene; a removed one rests on a surface instead of floating there."""

    source = baseline_environment or environment
    result = environment
    for kind, present in states.items():
        for item in scene_items(source):
            if item.kind != kind:
                continue
            moved = scrub_object(result, item.noun)
            if present:
                result = moved
            elif moved != result:
                verb = "rest" if item.noun.lower() in _PLURAL_ONLY else "rests"
                result = (
                    f"{moved} The {item.phrase or item.noun} {verb} {pick_surface(source)}.".strip()
                )  # noqa: E501
    return result
