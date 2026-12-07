from langchain_core.messages import HumanMessage

from tools import reporting_tools


def test_generate_report_uses_shared_ollama_client(
    monkeypatch,
):
    captured = {}

    class FakeOllama:
        def invoke(self, messages):
            captured["messages"] = messages
            return type(
                "FakeResponse",
                (),
                {"content": "# Report"},
            )()

    monkeypatch.setattr(
        reporting_tools,
        "load_reporting_prompt",
        lambda workflow_data: "Report prompt",
    )
    monkeypatch.setattr(
        reporting_tools,
        "get_local_llm",
        lambda: FakeOllama(),
    )

    report = reporting_tools.generate_report(
        {"predicted_accent": "Indian English"}
    )

    assert report == "# Report"
    assert captured["messages"] == [
        HumanMessage(content="Report prompt")
    ]
