"""Simple metrics for short-answer knowledge probes."""

import re
import string


def normalize(text: str, case_sensitive: bool = False) -> str:
    if not case_sensitive:
        text = text.casefold()
    text = text.translate(str.maketrans({mark: " " for mark in string.punctuation}))
    text = re.sub(r"\b(a|an|the)\b", " ", text)
    return " ".join(text.split())


def exact_match(prediction: str, target: str, case_sensitive: bool = False) -> bool:
    return normalize(prediction, case_sensitive) == normalize(target, case_sensitive)


def accuracy(predictions: list[str], targets: list[str]) -> float:
    if len(predictions) != len(targets):
        raise ValueError("Predictions and targets must have the same length")
    if not predictions:
        raise ValueError("At least one prediction is required")
    return sum(exact_match(p, t) for p, t in zip(predictions, targets)) / len(
        predictions
    )

