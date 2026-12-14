import llm_eval_kit


def test_version():
    assert llm_eval_kit.__version__ == "0.1.0"


def test_importable():
    assert hasattr(llm_eval_kit, "__version__")
