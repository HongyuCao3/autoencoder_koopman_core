"""Measured count y and official pass/fail for one ctrl_bench item.

`passed` always calls the benchmark's own checker; `measure` is the scalar the
controller sees and uses the same counting rule as that checker.
"""
from __future__ import annotations

import re
import string

from ifbench import instructions_util
from ifbench.instructions_registry import INSTRUCTION_DICT
from collie.constraints import (All, Constraint, Count, ForEach, InputLevel, Position, Reduction,
                                Relation, TargetLevel)


def _count(level: str, relation: str) -> Constraint:
    return Constraint(target_level=TargetLevel(level), transformation=Count(), relation=Relation(relation))


def _position(level: str, position) -> Constraint:
    return Constraint(target_level=TargetLevel(level), transformation=Position(position), relation=Relation("=="))


def _each(level: str, inner, relation: str, unit: str) -> Constraint:
    return Constraint(input_level=InputLevel(unit), target_level=TargetLevel(level),
                      transformation=ForEach(inner), relation=Relation(relation), reduction=Reduction("all"))


def _without() -> Constraint:
    return Constraint(target_level=TargetLevel("word"), transformation=ForEach(...), relation=Relation("not in"))


def _exact_characters() -> Constraint:
    constraint = _count("character", "==")
    constraint.input_level = None  # as in the released c04 objects
    return constraint


# COLLIE-v1 structures with a count target, rebuilt from the library's classes.
# data.py asserts each one prints identically to the released object.
COLLIE = {
    "c01": lambda: _count("character", ">="),
    "c02": lambda: All(_count("character", "=="), _position("character", [3, 7, 10])),
    "c03": lambda: All(_count("character", "=="), _position("character", -1)),
    "c04": _exact_characters,
    "c05": lambda: All(_count("word", "=="), _position("word", [3, 7, 10])),
    "c06a": lambda: All(_count("word", ">="), _each("character", Count(), "<=", "word")),
    "c09": lambda: All(_count("sentence", "=="), _without(), _without(), _without()),
    "c10": lambda: All(_count("sentence", "=="), _each("word", Count(), ">=", "sentence"),
                       _each("word", Count(), "<=", "sentence")),
    "c11": lambda: All(_count("sentence", ">="), _each("word", Count(), ">=", "sentence")),
    "c12": lambda: All(_count("sentence", "=="), _each("word", Position(-1), "==", "sentence")),
}


def unique_words(text: str) -> int:
    return len({w.strip(string.punctuation + " ") for w in text.lower().split()})


def paragraphs(text: str) -> int:
    return len([p for p in re.split(r"\s?\*\*\*\s?", text) if p.strip()])


IF_MEASURE = {
    "count:word_count_range": lambda t, k: instructions_util.count_words(t),
    "length_constraints:number_words": lambda t, k: instructions_util.count_words(t),
    "count:unique_word_count": lambda t, k: unique_words(t),
    "length_constraints:number_sentences": lambda t, k: instructions_util.count_sentences(t),
    "length_constraints:number_paragraphs": lambda t, k: paragraphs(t),
    "keywords:frequency": lambda t, k: len(re.findall(k["keyword"].strip(), t, flags=re.IGNORECASE)),
}


def _collie(item: dict):
    return COLLIE[item["constraint_id"]](), item["kwargs"]["targets"]


def measure(item: dict, text: str) -> int:
    if item["benchmark"] == "collie":
        constraint, _ = _collie(item)
        first = constraint.callables[0] if isinstance(constraint, All) else constraint
        return int(first.extract(text))
    return int(IF_MEASURE[item["constraint_id"]](text, item["kwargs"]))


def passed(item: dict, text: str) -> bool:
    """The official verdict on the item's target constraint; empty text fails, as in IFEval."""
    if not text.strip():
        return False
    if item["benchmark"] == "collie":
        constraint, targets = _collie(item)
        return bool(constraint.check(text, targets))
    checker = INSTRUCTION_DICT[item["constraint_id"]](item["constraint_id"])
    checker.build_description(**item["kwargs"])
    return bool(checker.check_following(text))


def reward(item: dict, text: str) -> float:
    """Score handed to TMPC and RE-Control: pass minus the relative distance to the allowed range."""
    y, (lo, hi) = measure(item, text), item["allowed"]
    gap = max(lo - y, 0) if hi is None else max(lo - y, y - hi, 0)
    return float(passed(item, text)) - min(gap / max(item["reference"], 1), 1.0)
