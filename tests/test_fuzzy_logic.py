"""Tests for the fuzzy logic engine on its own (no text involved)."""

import pytest

from fuzzy_sentiment.fuzzy_logic import (
    Defuzzifier,
    FuzzyKnowledgeBase,
    FuzzyRule,
    FuzzyVariable,
    InferenceEngine,
    Trapezoid,
    Triangle,
    run_fuzzy_system,
)
from fuzzy_sentiment.rules import build_knowledge_base


def test_triangle_shape():
    triangle = Triangle(0, 5, 10)
    assert triangle.membership(-1) == 0
    assert triangle.membership(0) == 0
    assert triangle.membership(2.5) == 0.5
    assert triangle.membership(5) == 1
    assert triangle.membership(7.5) == 0.5
    assert triangle.membership(10) == 0


def test_trapezoid_with_flat_left_side():
    shape = Trapezoid(0, 0, 2, 4)
    assert shape.membership(0) == 1
    assert shape.membership(2) == 1
    assert shape.membership(3) == 0.5
    assert shape.membership(5) == 0


def test_trapezoid_rejects_points_out_of_order():
    with pytest.raises(ValueError):
        Trapezoid(3, 2, 1, 0)


def test_centroid_of_a_symmetric_triangle_is_its_peak():
    variable = FuzzyVariable("x", 0, 10, {"middle": Triangle(2, 5, 8)})
    result = Defuzzifier().defuzzify(variable, {"middle": 1.0})
    assert result == pytest.approx(5.0, abs=1e-6)


def test_defuzzify_returns_none_when_no_rule_fired():
    variable = FuzzyVariable("x", 0, 10, {"middle": Triangle(2, 5, 8)})
    assert Defuzzifier().defuzzify(variable, {"middle": 0.0}) is None


def make_small_system():
    temperature = FuzzyVariable("temp", 0, 40, {"cold": Trapezoid(0, 0, 10, 20), "hot": Trapezoid(20, 30, 40, 40)})
    humidity = FuzzyVariable("humid", 0, 1, {"dry": Trapezoid(0, 0, 0.3, 0.6), "wet": Trapezoid(0.4, 0.7, 1, 1)})
    fan = FuzzyVariable("fan", 0, 10, {"slow": Triangle(0, 2, 5), "fast": Triangle(5, 8, 10)})
    rules = [
        FuzzyRule({"temp": ["hot"], "humid": ["wet"]}, "fan", "fast", "hot and humid"),
        FuzzyRule({"temp": ["cold"]}, "fan", "slow", "cold"),
        FuzzyRule({"humid": ["dry", "wet"]}, "fan", "slow", "any humidity", weight=0.5),
    ]
    return FuzzyKnowledgeBase([temperature, humidity], [fan], rules)


def test_and_uses_minimum_and_or_uses_maximum():
    knowledge_base = make_small_system()
    engine = InferenceEngine(knowledge_base)
    memberships = {"temp": {"cold": 0.0, "hot": 0.8}, "humid": {"dry": 0.2, "wet": 0.6}}
    strengths = engine.fire_rules(memberships)
    assert strengths[0][1] == 0.6          # min(0.8, 0.6)
    assert strengths[1][1] == 0.0
    assert strengths[2][1] == 0.3          # max(0.2, 0.6) * weight 0.5


def test_combining_keeps_the_strongest_rule_per_output_term():
    knowledge_base = make_small_system()
    engine = InferenceEngine(knowledge_base)
    fired = [(knowledge_base.rules[1], 0.4), (knowledge_base.rules[2], 0.7)]
    combined = engine.combine(fired)
    assert combined["fan"]["slow"] == 0.7
    assert combined["fan"]["fast"] == 0.0


def test_full_run_moves_the_output_toward_the_fired_rule():
    knowledge_base = make_small_system()
    hot_and_wet = run_fuzzy_system(knowledge_base, {"temp": 35, "humid": 0.9})
    cold = run_fuzzy_system(knowledge_base, {"temp": 5, "humid": 0.1})
    assert hot_and_wet["outputs"]["fan"] > cold["outputs"]["fan"]


def test_rules_with_typos_are_rejected():
    variable = FuzzyVariable("x", 0, 1, {"low": Triangle(0, 0.5, 1)})
    bad_rule = FuzzyRule({"x": ["hihg"]}, "x", "low", "typo")
    with pytest.raises(ValueError):
        FuzzyKnowledgeBase([variable], [variable], [bad_rule])


def test_sentiment_knowledge_base_is_valid_and_covers_the_whole_polarity_range():
    knowledge_base = build_knowledge_base()
    for step in range(-100, 101):
        polarity = step / 100
        numbers = {"polarity": polarity, "sarcasm": 0.0, "mixedness": 0.0, "neutrality": 0.0, "evidence": 0.5}
        result = run_fuzzy_system(knowledge_base, numbers)
        assert result["outputs"]["sentiment"] is not None, "no rule fired at polarity %s" % polarity
