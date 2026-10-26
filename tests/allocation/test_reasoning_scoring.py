from research.run_reasoning import final_number, normalize_number
from research.scoring import last_number


def test_only_explicit_numeric_finals_are_scored():
    assert final_number("I considered 18 and 20") is None
    assert final_number("reasoning\n#### 1,200") == normalize_number("1200")
    assert final_number(r"The final answer is \boxed{18.0}") == normalize_number("18")


def test_format_sensitivity_keeps_rules_distinct():
    text = "The total is $1,200.50."
    assert final_number(text) is None
    assert last_number(text) == normalize_number("1200.5")
    assert last_number("No numeric result.") is None
