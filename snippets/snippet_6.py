import re, unicodedata
from dspy.evaluate import Metric

def normalize(s: str) -> str:
    s = unicodedata.normalize("NFKC", s).lower().strip()
    s = re.sub(r"[\s\u200b]+", " ", s)           # colapsa espacios y zero-width
    s = re.sub(r"[^\w\s]", "", s)               # quita puntuación
    return s

def em_metric(example, pred, trace=None) -> float:
    gold = normalize(example.response)
    pred_n = normalize(pred.answer)
    # Soporta aliases separados por "|"
    candidates = [c.strip() for c in gold.split("|") if c.strip()]
    return float(pred_n in candidates)

exact_match = Metric(em_metric, name="exact_match_norm")