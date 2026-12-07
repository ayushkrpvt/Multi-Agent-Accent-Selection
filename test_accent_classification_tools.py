from types import SimpleNamespace

from tools import accent_classification_tools


class FakeClassifier:
    hparams = SimpleNamespace(
        label_encoder=SimpleNamespace(
            ind2lab={
                0: "indian",
                1: "singapore",
                2: "us",
            }
        )
    )

    def classify_file(self, _audio_path):
        import torch

        return (
            torch.tensor([[0.489, 0.298, -0.127]]),
            None,
            None,
            None,
        )


def test_predict_accent_preserves_cosine_scores(
    tmp_path,
    monkeypatch,
):
    audio_path = tmp_path / "audio.wav"
    audio_path.touch()
    monkeypatch.setattr(
        accent_classification_tools,
        "get_accent_classifier",
        lambda: FakeClassifier(),
    )

    prediction = accent_classification_tools.predict_accent(
        str(audio_path)
    )

    assert prediction["predicted_accent"] == "indian"
    assert prediction["model_score"] == 0.489
    assert prediction["second_model_score"] == 0.298
    assert abs(prediction["score_margin"] - 0.191) < 1e-6
    assert prediction["top_predictions"] == [
        {"accent": "indian", "score": 0.489},
        {"accent": "singapore", "score": 0.298},
        {"accent": "us", "score": -0.127},
    ]
