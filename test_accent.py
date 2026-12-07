from pathlib import Path
from tempfile import TemporaryDirectory

from speechbrain.inference.classifiers import EncoderClassifier
from speechbrain.utils.fetching import LocalStrategy


PROJECT_ROOT = Path(__file__).resolve().parent
MODEL_DIR = PROJECT_ROOT / "models" / "accent_ecapa"
AUDIO_PATH = (
    PROJECT_ROOT
    / "data"
    / "audio"
    / "20261203_055114_e1bde4e8"
    / "normalized_audio.wav"
)


def main() -> None:
    if not AUDIO_PATH.is_file():
        raise FileNotFoundError(
            f"Audio file was not found: {AUDIO_PATH}"
        )

    with TemporaryDirectory(prefix="accent-model-") as savedir:
        classifier = EncoderClassifier.from_hparams(
            source=str(MODEL_DIR),
            savedir=savedir,
            local_strategy=LocalStrategy.COPY,
            overrides={
                "pretrained_path": str(MODEL_DIR),
            },
        )
        classifier.hparams.label_encoder.expect_len(
            classifier.hparams.n_languages
        )
        _, score, _, text_label = classifier.classify_file(
            AUDIO_PATH.as_posix()
        )

    print(f"Audio: {AUDIO_PATH}")
    print(f"Predicted accent: {text_label[0]}")
    print(
        "Model score (cosine similarity, not confidence): "
        f"{score[0].item():.4f}"
    )


if __name__ == "__main__":
    main()
