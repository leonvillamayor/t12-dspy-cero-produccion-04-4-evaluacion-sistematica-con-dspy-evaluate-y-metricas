from dspy.evaluate.metrics import answer_exact_match, answer_passage_match
import dspy

class HybridAnswerMetric:
    """EM normalizado; si falla, FAI >= threshold."""
    def __init__(self, fai_threshold: float = 0.8):
        self.th = fai_threshold

    def __call__(self, example, pred, trace=None) -> float:
        if answer_exact_match(example, pred, trace):   # usa el built-in
            return 1.0
        return float(answer_passage_match(example, pred, trace) >= self.th)

metric = HybridAnswerMetric(fai_threshold=0.8)

evaluate = dspy.Evaluate(
    devset=devset,
    metric=metric,
    num_threads=8,
    display_progress=True,
    display_table=5,
)
result = evaluate(program)
print(f"Hybrid score: {result:.3f}")