from app.config import Settings
from app.llm import build_llm_provider
from app.llm.stub_provider import StubProvider


def test_build_llm_provider_returns_stub_when_configured():
    provider = build_llm_provider(Settings(llm_provider="stub"))
    assert isinstance(provider, StubProvider)
    assert provider.model_name == "stub"


def test_stub_streams_a_citation_in_more_than_one_piece():
    provider = StubProvider()
    pieces = list(provider.stream("system rules", "the question and its sources"))

    assert len(pieces) > 1  # it streams, rather than returning the whole answer at once
    assert "[1]" in "".join(pieces)  # cites the first source
    assert "[1]" not in max(pieces, key=len)  # and the marker is split across pieces


def test_stub_ignores_its_input_and_is_deterministic():
    provider = StubProvider()
    first = "".join(provider.stream("a", "b"))
    second = "".join(provider.stream("different", "inputs entirely"))
    assert first == second
