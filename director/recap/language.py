"""The input-language boundary for user commands.

The deterministic control rules for actions, posture, walking, camera, accessories and reference
intent read one canonical English command vocabulary. ``command_text`` recognizes complete Chinese
imperative clauses from a bounded core grammar and renders each one in that vocabulary:

* clause = [polite wrapper] [negation] command [count] [duration] [final particle]
* command = a catalog gesture, posture, turn, walk or camera move, or an object or wearable verb
  with its operand, in verb-object order or in the 把/将 disposal order. A negation may stand
  before the clause or between the operand and the verb.
* clauses are separated by punctuation or by an explicit sequence word.

A clause that is not a complete supported command stays verbatim. Questions, descriptions,
quoted speech, conditions and unknown verbs are examples. An utterance that contains a condition
or quoted text is returned unchanged. Object operands stay verbatim. Only an operand that is
exactly one of the closed wearable categories used by the accessory and garment slots is named
in English. Text without CJK characters is returned unchanged. The function is pure, has no
network or model dependency, and is idempotent.
"""

from __future__ import annotations

import re
from collections.abc import Callable
from dataclasses import dataclass

_CJK = re.compile(r"[\u3400-\u9fff]")


_DIGITS = {"一": 1, "二": 2, "两": 2, "三": 3, "四": 4, "五": 5, "六": 6, "七": 7, "八": 8, "九": 9}
_NUMBER = r"(?:\d+(?:\.\d+)?|[一二两三四五六七八九]?十[一二三四五六七八九]?|[一二两三四五六七八九]|半)"


def _number(token: str) -> str:
    if token == "半":
        return "0.5"
    if token[0].isdigit():
        return token
    if "十" not in token:
        return str(_DIGITS[token])
    tens, _, ones = token.partition("十")
    return str(_DIGITS.get(tens, 1) * 10 + _DIGITS.get(ones, 0))


_SIDE = {"左": "left", "右": "right", "前": "forward", "后": "backward"}
_HAND = {"左": "left hand", "右": "right hand", "双": "both hands", "两": "both hands"}


def _fixed(english: str) -> Callable[[re.Match[str]], str]:
    return lambda _match: english


# Catalog commands without an operand: (pattern, English).
_ACTIONS: tuple[tuple[str, Callable[[re.Match[str]], str]], ...] = (
    (r"挥(?:挥|一挥|一下)?手|招(?:招)?手|摆(?:摆)?手", _fixed("wave")),
    (r"点(?:点|一下|个)?头", _fixed("nod")),
    (r"摇(?:摇|一下)?头", _fixed("shake your head")),
    (r"拍(?:拍)?手|鼓(?:鼓)?掌", _fixed("clap")),
    (r"鞠(?:一|个|一个)?躬", _fixed("bow")),
    (r"跳(?:一跳|一下|起来)", _fixed("jump")),
    (r"微笑|笑(?:一笑|一下)", _fixed("smile")),
    (r"坐(?:下来|下|好)", _fixed("sit down")),
    (r"站(?:起来|起身|好)|起立", _fixed("stand up")),
    (r"躺下(?:来)?", _fixed("lie down")),
    (r"跪下(?:来)?", _fixed("kneel down")),
    (r"蹲下(?:来)?", _fixed("squat down")),
    (r"(?:原地)?转(?:一|个|一整)圈", _fixed("spin around once")),
    (r"转(?:过|个)?身(?:来|去)?", _fixed("turn around")),
    (r"(?:向|往|朝)(?P<side>[左右])(?:边)?(?:转头|扭头|回头)",
     lambda m: f"turn your head {_SIDE[m['side']]}"),
    (r"转头|扭头|回头", _fixed("turn your head")),
    (r"(?:向|往|朝)(?P<side>[左右])(?:边)?转", lambda m: f"turn {_SIDE[m['side']]}"),
    (rf"(?:向|往|朝)(?P<side>[左右前后])(?:边|面)?(?:走|移动)(?:(?P<steps>{_NUMBER})步)?",
     lambda m: (f"walk {_number(m['steps'])} steps " if m["steps"] else "walk ")
     + _SIDE[m["side"]]),
    (r"后退|退后", _fixed("walk backward")),
    (r"前进", _fixed("walk forward")),
    (r"镜头(?:拉近|推近|靠近)", _fixed("move the camera closer")),
    (r"镜头(?:拉远|远离)", _fixed("move the camera farther away")),
    (r"镜头(?:向|往)(?P<side>[左右])(?:移|摇|移动)", lambda m: f"pan {_SIDE[m['side']]}"),
    (r"举起?(?P<side>[左右双两])(?:只)?手", lambda m: f"raise your {_HAND[m['side']]}"),
    (r"举(?:起)?手", _fixed("raise your hand")),
    (r"放下(?P<side>[左右双两])(?:只)?手", lambda m: f"lower your {_HAND[m['side']]}"),
)

# Verbs that take an operand: (pattern, English).
_OBJECT_VERBS = (
    (r"拿起(?:来)?|捡起(?:来)?|拿出(?:来)?|拿上", "pick up"),
    (r"放下(?:来)?|放回(?:去)?|搁下", "put down"),
    (r"扔掉|丢掉|扔了|丢了", "throw away"),
    (r"拿着|握着|端着|捧着|提着|拿|握|端|捧", "hold"),
)
_WEAR_VERBS = (
    (r"穿上|穿好|换上|戴上|戴好|戴回|穿|戴", "put on"),
    (r"脱掉|脱下(?:来)?|脱了|摘掉|摘下(?:来)?|摘了|取下", "take off"),
)
# The closed wearable categories that the accessory and garment slots key on.
_WEARABLE = {
    "眼镜": "glasses", "墨镜": "sunglasses", "太阳镜": "sunglasses", "帽子": "hat",
    "口罩": "mask", "面具": "mask", "手表": "watch", "项链": "necklace", "耳环": "earrings",
    "手套": "gloves", "戒指": "ring", "手镯": "bracelet", "围巾": "scarf", "围裙": "apron",
    "外套": "coat", "大衣": "coat", "雨衣": "raincoat", "夹克": "jacket", "衬衫": "shirt",
    "上衣": "shirt", "连衣裙": "dress", "裙子": "skirt", "裤子": "pants", "鞋子": "shoes",
    "鞋": "shoes", "衣服": "clothes", "背包": "backpack",
}

_POLITE = r"(?:请你|请|麻烦你|帮我|你|您)?(?P<modal>能不能|能否|可以|能)?"
_NEGATION = r"(?:不要|不用|不许|不准|别|勿)"
_ADVERB = r"(?:先|再|暂时|还是)?"
# 吗 closes a polite request (你能挥挥手吗) but otherwise asks a question (你戴眼镜吗).
_PARTICLE = r"(?:吧|啊|呀|哦|啦|嘛)?(?P<question>吗|呢)?"
# Characters that head a predicate, modal, negation or question, which a plain object operand
# never contains (放下杯子不行, 放下杯子的人是小明, 拿起杯子会洒水吗).
_PREDICATE_CHARACTER = re.compile(r"[不没别是会能要吗呢吧了很都也还就]|可以|的人")
_OPERAND = r"[^\s把将]{1,16}?"
_HAND_PLACE = r"(?:(?:在|到|进)(?P<place>[左右双两])(?:只)?手(?:上|里|中)?)?"
_TOOL = r"(?:用(?P<tool>[左右双两])(?:只)?手)?"


def _alternatives(table) -> str:
    """One alternation of the table's patterns; each entry is re-matched for its own groups."""

    return "|".join(f"(?:{re.sub(r'\(\?P<\w+>', '(?:', pattern)})" for pattern, *_ in table)


_ACTION_RES = tuple((re.compile(pattern), render) for pattern, render in _ACTIONS)
_VERB_TABLE = tuple(
    (re.compile(pattern), english) for pattern, english in _OBJECT_VERBS + _WEAR_VERBS
)
_VERB = _alternatives(_OBJECT_VERBS + _WEAR_VERBS)
_MODIFIERS = (
    rf"(?:(?P<count>{_NUMBER})(?:次|下|遍))?"
    rf"(?:(?:保持|持续)?(?P<seconds>{_NUMBER})(?:个)?秒(?:钟)?)?"
)
_INTRANSITIVE = re.compile(
    rf"{_POLITE}(?P<neg>{_NEGATION})?{_ADVERB}(?:保持|持续)?"
    rf"(?P<action>{_alternatives(_ACTIONS)}){_MODIFIERS}{_PARTICLE}"
)
_VERB_OBJECT = re.compile(
    rf"{_POLITE}(?P<neg>{_NEGATION})?{_ADVERB}{_TOOL}(?P<verb>{_VERB})"
    rf"(?P<operand>{_OPERAND}){_HAND_PLACE}{_PARTICLE}"
)
_DISPOSAL = re.compile(
    rf"{_POLITE}(?P<neg>{_NEGATION})?{_TOOL}[把将](?P<operand>{_OPERAND}){_ADVERB}"
    rf"(?P<inner>{_NEGATION})?{_ADVERB}(?:(?P<put>放)(?=(?:在|到|进)[左右双两])|(?P<verb>{_VERB}))"
    rf"{_HAND_PLACE}{_PARTICLE}"
)


@dataclass(frozen=True)
class Command:
    """One recognized clause."""

    action: str
    operand: str = ""
    negated: bool = False

    def render(self) -> str:
        text = f"{self.action} {self.operand}".strip()
        return f"do not {text}" if self.negated else text


def _operand(raw: str) -> str:
    """Name a closed wearable category in English; keep every other operand verbatim."""

    demonstrative = re.match(r"(这|那)(?:个|件|顶|副|只|双|条)?", raw)
    rest = raw[demonstrative.end():] if demonstrative else raw
    if rest in _WEARABLE:
        lead = ("this " if demonstrative[1] == "这" else "that ") if demonstrative else "the "
        return lead + _WEARABLE[rest]
    return raw


def _modifiers(match: re.Match[str]) -> str:
    parts = []
    if match["count"]:
        number = _number(match["count"])
        parts.append({"1": "once", "2": "twice"}.get(number, f"{number} times"))
    if match["seconds"]:
        parts.append(f"for {_number(match['seconds'])}s")
    return " ".join(parts)


def parse_command_clause(clause: str) -> Command | None:
    """Return the command one complete clause states, or ``None`` when it is not one."""

    text = clause.strip()
    match = _INTRANSITIVE.fullmatch(text)
    if match is not None and match["question"] and not match["modal"]:
        return None
    if match is not None:
        for pattern, render in _ACTION_RES:
            action = pattern.fullmatch(match["action"])
            if action is not None:
                english = " ".join(part for part in (render(action), _modifiers(match)) if part)
                return Command(english, negated=bool(match["neg"]))
    for form in (_DISPOSAL, _VERB_OBJECT):
        match = form.fullmatch(text)
        if match is None:
            continue
        if (match["question"] and not match["modal"]) or _PREDICATE_CHARACTER.search(
            match["operand"]
        ):
            return None
        if form is _DISPOSAL and match["put"]:
            english = "hold"
        else:
            english = next(
                english for pattern, english in _VERB_TABLE if pattern.fullmatch(match["verb"])
            )
        if match["operand"].endswith(("来", "去")):
            # Verb, object and a directional complement (放下心来) is not a plain object command.
            return None
        operand = _operand(match["operand"])
        side = match["place"] or match["tool"]
        # A one-character verb is too common in ordinary prose to start a command on its own:
        # it needs a closed wearable operand or an explicit hand.
        if len(match["verb"] or "") == 1 and operand == match["operand"] and not side:
            return None
        if side:
            operand = f"{operand} in your {_HAND[side]}"
        negated = bool(match["neg"]) or bool(match.groupdict().get("inner"))
        return Command(english, operand, negated)
    return None


_QUOTED = re.compile(r"[\"“”'‘’「」『』]")
_CONDITION = re.compile(r"如果|要是|假如|假设|万一|若是|的话|除非|是否")
_SEPARATOR = re.compile(r"(\s*(?:[，,。.；;！!？?、]|然后|之后|接着|随后|接下来)\s*)")
_SEQUENCE_WORD = re.compile(r"然后|之后|接着|随后|接下来")
_PUNCTUATION = {"，": ",", "、": ",", "。": ".", "；": ";", "！": "!", "？": "?"}


def _clause_commands(clause: str) -> list[str] | None:
    """Render one clause, or a ``先A再B`` pair, when every part is a supported command."""

    body = clause.strip()
    lead = body[:1] if body[:1] in ("先", "再") else ""
    body = body[len(lead):]
    # 先A再B names two commands; try the sequence split before a verb may swallow 再.
    for index in (i for i, char in enumerate(body) if char == "再" and 0 < i < len(body) - 1):
        first = parse_command_clause(body[:index])
        second = parse_command_clause(body[index + 1 :])
        if first is not None and second is not None:
            return [first.render(), second.render()]
    command = parse_command_clause(body)
    if command is not None:
        # A clause opened by 再 ("then") continues the sequence the previous clause began.
        return [("then " if lead == "再" else "") + command.render()]
    return None


def command_text(text: object) -> str:
    """Render supported Chinese command clauses in the canonical English control vocabulary.

    Unrecognized clauses stay verbatim. Text without CJK characters, or with a condition or
    quoted text, is returned unchanged.
    """

    value = str(text or "")
    if not _CJK.search(value) or _QUOTED.search(value) or _CONDITION.search(value):
        return value
    pieces = _SEPARATOR.split(value)
    rendered: list[str] = []
    changed = parsed = False
    for index, piece in enumerate(pieces):
        if index % 2:
            stripped = _PUNCTUATION.get(piece.strip(), piece.strip())
            if _SEQUENCE_WORD.fullmatch(stripped):
                rendered.append(" then ")
            else:
                # A polite request (你能挥挥手吗？) is a command, not a question.
                rendered.append(("." if parsed and stripped == "?" else stripped) + " ")
            continue
        if not piece.strip():
            continue
        commands = _clause_commands(piece)
        parsed = commands is not None
        if commands is None:
            rendered.append(piece.strip())
        else:
            changed = True
            rendered.append(" then ".join(commands))
    if not changed:
        return value
    result = "".join(rendered)
    result = re.sub(r"\s*,\s*then\s+", ", then ", result)
    return " ".join(result.split()).strip(" ,;")


__all__ = ["Command", "command_text", "parse_command_clause"]
