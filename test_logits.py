from tools.accent_classification_tools import (
    get_accent_classifier
)

classifier = get_accent_classifier()

out_prob, score, index, label = (
    classifier.classify_file(
        r"data\audio\test_1\normalized_audio.wav"
    )
)

print(type(out_prob))
print(out_prob)

print(score)
print(index)
print(label)