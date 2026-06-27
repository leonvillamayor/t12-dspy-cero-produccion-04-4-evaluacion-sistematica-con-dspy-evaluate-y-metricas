import dspy
import json

# Opción 1: lista de dspy.Example (recomendado para dev)
examples = [
    dspy.Example(question="¿Cuál es la capital de Francia?", answer="París").with_inputs("question"),
    dspy.Example(question="Resume este contrato", context=doc, answer=summary).with_inputs("question", "context"),
]

# Opción 2: lista de dicts con keys == nombres de campos del Signature
devset = [
    {"question": q, "context": c, "answer": a} for q, c, a in rows
]

# Opción 3: carga desde JSONL (ideal para versionado en git)
def load_jsonl(path):
    with open(path) as f:
        return [dspy.Example(**json.loads(line)).with_inputs("question", "context")
                for line in f if line.strip()]