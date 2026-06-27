def llm_judge_metric(example, pred, trace=None):
    verdict = judge(
        question=example.question,
        reference=example.answer,
        prediction=pred.answer,
    )
    return int("1" in verdict.score)

evaluator = dspy.Evaluate(
    devset=devset,
    metric=llm_judge_metric,
    num_threads=16,
    display_progress=True,
    display_table=5,
)
result = evaluator(program)