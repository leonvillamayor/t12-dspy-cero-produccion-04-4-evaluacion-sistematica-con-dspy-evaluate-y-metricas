import dspy

class QA(dspy.Signature):
    """Responde preguntas técnicas con precisión."""
    question: str = dspy.InputField()
    answer: str = dspy.OutputField()

class SimpleQA(dspy.Module):
    def __init__(self):
        super().__init__()
        self.step = dspy.Predict(QA)

    def forward(self, question):
        return self.step(question=question)

def exact_match(example, pred, trace=None):
    return example.answer.strip().lower() == pred.answer.strip().lower()

devset = [
    dspy.Example(question="¿Qué hace Adam?", answer="Optimizador adaptativo basado en momentos").with_inputs("question"),
    dspy.Example(question="¿Qué es un LLM?", answer="Modelo de lenguaje grande").with_inputs("question"),
]

evaluator = dspy.Evaluate(
    devset=devset,
    metric=exact_match,
    num_threads=4,
    display_progress=True,
    display_table=True,
    return_outputs=True,
)

program = SimpleQA()
dspy.configure(lm=dspy.LM("openai/gpt-4o-mini"))

score, outputs = evaluator(program)
print(f"Score: {score:.3f}")