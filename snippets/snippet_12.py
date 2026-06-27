def contextual_precision(example, pred, trace=None):
    return judge_precision(
        question=example.question,
        contexts=pred.retrieved_contexts,
        reference=example.answer,
    )

def faithfulness(example, pred, trace=None):
    return judge_faithful(
        contexts=pred.retrieved_contexts,
        answer=pred.answer,
    )

def answer_relevance(example, pred, trace=None):
    return judge_relevant(question=example.question, answer=pred.answer)

def contextual_recall(example, pred, trace=None):
    return judge_recall(reference=example.answer, contexts=pred.retrieved_contexts)

# Compuesta: media geométrica para penalizar debilidad en cualquier eje
def rag_quality(example, pred, trace=None):
    scores = [faithfulness, answer_relevance, contextual_precision, contextual_recall]
    vals = [s(example, pred) for s in scores]
    return (math.prod(vals)) ** (1 / len(vals))