"""Inference-only rejection for FaunaLens. Unknown has no softmax output."""
import numpy as np

MIN_CONFIDENCE = {"cnn": 0.35, "mobilenetv2": 0.80}
MIN_ALIGNMENT = 0.125


def checked_probabilities(values, n_classes):
    probs = np.asarray(values, dtype=np.float32)
    if (probs.shape != (n_classes,) or not np.isfinite(probs).all()
            or (probs < 0).any() or (probs > 1).any()
            or not np.isclose(probs.sum(), 1.0, atol=1e-4)):
        raise ValueError("Keluaran model tidak valid.")
    return probs


def feature_alignment(features, kernel, top):
    """Cosine between a pooled MobileNetV2 embedding and its centered class weight.

    Removing the shared component keeps evidence common to all classes
    from affecting this score. This heuristic is not a probability.
    """
    vector = np.asarray(features, dtype=np.float32)
    weights = np.asarray(kernel, dtype=np.float32)
    if (vector.ndim != 1 or weights.ndim != 2 or weights.shape[0] != vector.size
            or not 0 <= top < weights.shape[1] or not np.isfinite(vector).all()
            or not np.isfinite(weights).all()):
        raise ValueError("Fitur MobileNetV2 tidak valid.")
    direction = weights[:, top] - weights.mean(axis=1)
    denom = np.linalg.norm(vector) * np.linalg.norm(direction)
    if denom <= 1e-8:
        return 0.0
    return float(np.clip(vector @ direction / denom, -1.0, 1.0))


def rejection_reason(key, confidence, alignment):
    if not np.isfinite([confidence, alignment]).all():
        raise ValueError("Skor penyaringan tidak valid.")
    if alignment < MIN_ALIGNMENT:
        return "Ciri foto kurang cocok dengan 10 jenis hewan yang dikenali."
    if confidence < MIN_CONFIDENCE[key]:
        return "Skor model terlalu rendah untuk memilih satu jenis hewan."
    return None
