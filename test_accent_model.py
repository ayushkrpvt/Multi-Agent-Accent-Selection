from pathlib import Path
from tempfile import TemporaryDirectory

from speechbrain.inference.classifiers import (
    EncoderClassifier,
)
from speechbrain.utils.fetching import (
    LocalStrategy,
)

MODEL_DIR = (
    Path(__file__).resolve().parent
    / "models"
    / "accent_ecapa"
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

print("MODEL LOADED")