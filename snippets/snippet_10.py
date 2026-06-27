import dspy

class JudgeAnswer(dspy.Signature):
    """Evalúa si la respuesta del sistema es correcta respecto a la referencia."""

    question = dspy.InputField()
    reference = dspy.InputField()
    prediction = dspy.InputField()

    reasoning = dspy.OutputField(desc="Paso a paso comparando predicción vs referencia")
    score = dspy.OutputField(desc="1 si semánticamente equivalente, 0 si no", prefix="Score:")

judge = dspy.ChainOfThought(JudgeAnswer)