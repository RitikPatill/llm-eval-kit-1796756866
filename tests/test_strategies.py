from llm_eval_kit.strategies import exact_match, regex_match, llm_judge


def test_exact_match_pass():
    assert exact_match("4", "4") == 1.0


def test_exact_match_fail():
    assert exact_match("five", "4") == 0.0


def test_exact_match_strips_whitespace():
    assert exact_match(" 4 ", "4") == 1.0


def test_regex_pass():
    assert regex_match("hello", r"\w+") == 1.0


def test_regex_fail():
    assert regex_match("hello world", r"^\w+$") == 0.0


def test_llm_judge_parses_float():
    caller = lambda prompt: "0.9\nGreat answer"
    score = llm_judge(actual="Paris", expected="Paris", prompt="Capital of France?", caller=caller)
    assert score == 0.9


def test_llm_judge_bad_response():
    caller = lambda prompt: "totally invalid"
    score = llm_judge(actual="foo", expected="bar", prompt="test", caller=caller)
    assert score == 0.0
