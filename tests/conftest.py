import pytest


@pytest.fixture()
def mock_caller():
    """Returns a callable that echoes the last word of the prompt."""
    return lambda prompt: prompt.split()[-1]


@pytest.fixture()
def patched_runner():
    """EvalRunner with _call_llm replaced so no network is needed."""
    from llm_eval_kit import EvalSuite, EvalRunner

    def factory(suite: EvalSuite, response: str = "4"):
        runner = EvalRunner(suite)
        runner._call_llm = lambda prompt: response
        return runner

    return factory
