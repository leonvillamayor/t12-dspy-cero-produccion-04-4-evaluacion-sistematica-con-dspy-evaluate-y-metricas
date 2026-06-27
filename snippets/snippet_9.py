"""
Episodio 4 — Métricas deterministas en DSPy
============================================
Demuestra cómo construir un 'gate' de evaluación barato y reproducible
usando exact-match (built-in y custom) y una métrica FAI (Field-Aware Index)
que pondera múltiples campos de la predicción.

Requisitos:
    pip install dspy>=2.5
    export OPENAI_API_KEY=...   (o el provider que uses)
"""

from __future__ import annotations

import re
import unicodedata
from typing import Any, Optional

import dspy
from dspy import Example, Predict, Signature
from dspy.evaluate import Evaluate


# ---------------------------------------------------------------------------
# 1. Signature y módulo trivial (continuación natural de los eps. 1–3)
# ---------------------------------------------------------------------------
class QAWithReasoning(Signature):
    """Responde una pregunta de forma concisa y muestra el razonamiento."""

    question: str = dspy.InputField(desc="Pregunta del usuario")
    reasoning: str = dspy.OutputField(desc="Paso a paso, breve")
    answer: str = dspy.OutputField(desc="Respuesta final, concisa")


# ---------------------------------------------------------------------------
# 2. Métricas deterministas
# ---------------------------------------------------------------------------
def normalize(text: str) -> str:
    """Normaliza para comparaciones justas: minúsculas, sin tildes, sin espacios extra."""
    text = unicodedata.normalize("NFKD", text)
    text = "".join(c for c in text if not unicodedata.combining(c))
    text = text.lower().strip()
    text = re.sub(r"\s+", " ", text)
    # Quita puntuación trivial que mete ruido
    text = re.sub(r"[^\w\s]", "", text)
    return text


def exact_match_normalized(
    example: Example,
    pred: dspy.Prediction,
    trace: Optional[Any] = None,
) -> float:
    """
    Exact-match tolerante: ignora mayúsculas, tildes, espacios y puntuación.
    Útil cuando la verdad de oro puede variar en formato pero no en contenido.
    """
    gold = normalize(example.answer)
    guess = normalize(pred.answer)
    return 1.0 if gold == guess else 0.0


def fai_metric(
    example: Example,
    pred: dspy.Prediction,
    trace: Optional[Any] = None,
) -> float:
    """
    FAI (Field-Aware Index): combina varios sub-criterios con pesos.

    En este ejemplo:
        - 70 % exact-match normalizado sobre 'answer'
        - 20 % presencia de un razonamiento no vacío y de longitud razonable
        - 10 % bonus si el reasoning contiene palabras clave del gold

    Rango: [0.0, 1.0]. Es determinista y barato, ideal como 'gate' previo
    a un juez LLM-as-judge más costoso.
    """
    # Sub-criterio 1: exact-match de la respuesta final
    answer_score = exact_match_normalized(example, pred, trace) * 0.7

    # Sub-criterio 2: razonamiento estructuralmente válido
    reasoning = (pred.reasoning or "").strip()
    reasoning_score = 0.0
    if 10 <= len(reasoning) <= 600:
        reasoning_score = 0.2

    # Sub-criterio 3: solapamiento léxico ligero entre reasoning y gold
    bonus = 0.0
    if reasoning and example.answer:
        gold_tokens = set(normalize(example.answer).split())
        reason_tokens = set(normalize(reasoning).split())
        overlap = len(gold_tokens & reason_tokens) / max(len(gold_tokens), 1)
        bonus = min(overlap, 1.0) * 0.1

    return answer_score + reasoning_score + bonus


# Métrica built-in de DSPy, importada por referencia para reutilizarla:
#   from dspy.evaluate.metrics import answer_exact_match
# Se usa directamente al construir el evaluador.


# ---------------------------------------------------------------------------
# 3. Dataset de desarrollo (devset) — en producción se carga de JSON/CSV
# ---------------------------------------------------------------------------
def build_devset() -> list[Example]:
    raw = [
        ("¿Capital de Francia?",                "París",     "Es la capital de Francia"),
        ("¿Cuál es 2 + 2?",                     "4",         "Suma simple"),
        ("¿Quién escribió 'Cien años de soledad'?", "Gabriel García Márquez", "Autor colombiano"),
        ("¿Raíz cuadrada de 81?",               "9",         "9*9 = 81"),
        ("¿Color del cielo en un día despejado?", "Azul",     "Dispersión de Rayleigh"),
    ]
    return [
        Example(question=q, answer=a, reasoning=r).with_inputs("question")
        for q, a, r in raw
    ]


# ---------------------------------------------------------------------------
# 4. Programa a evaluar (un Predict directo, sin optimizadores aún)
# ---------------------------------------------------------------------------
def build_program() -> dspy.Module:
    return Predict(QAWithReasoning)


# ---------------------------------------------------------------------------
# 5. Orquestación de la evaluación con paralelización y trazabilidad
# ---------------------------------------------------------------------------
def run_evaluation(metric, devset, *, num_threads: int = 4) -> float:
    """
    Lanza una evaluación paralelizable. `display_progress=True` muestra una
    barra; `return_outputs=True` guarda las predicciones para análisis
    posterior de errores (clave para iterar sobre optimizadores).
    """
    evaluator = Evaluate(
        devset=devset,
        metric=metric,
        num_threads=num_threads,
        display_progress=True,
        return_outputs=True,
        provide_traceback=True,  # útil para depurar fallos en signatures
    )
    score, outputs = evaluator(build_program())
    print(f"\n→ Score global con {metric.__name__}: {score:.3f}\n")
    print("Detalle por ejemplo (para análisis de errores):")
    for ex, out in zip(devset, outputs):
        print(f"  Q      : {ex.question}")
        print(f"  Gold   : {ex.answer}")
        print(f"  Pred   : {getattr(out, 'answer', '<NA>')}")
        print("  ---")
    return score


# ---------------------------------------------------------------------------
# 6. Punto de entrada
# ---------------------------------------------------------------------------
def main() -> None:
    # Configura tu LM (en este curso ya lo hemos hecho en episodios previos).
    # Aquí usamos un stub de ejemplo; sustituye por tu provider real.
    lm = dspy.LM("openai/gpt-4o-mini")
    dspy.configure(lm=lm)

    devset = build_devset()

    print("=" * 60)
    print("Métrica 1: answer_exact_match (built-in, estricta)")
    print("=" * 60)
    from dspy.evaluate.metrics import answer_exact_match
    run_evaluation(answer_exact_match, devset)

    print("\n" + "=" * 60)
    print("Métrica 2: exact_match_normalized (custom, tolerante)")
    print("=" * 60)
    run_evaluation(exact_match_normalized, devset)

    print("\n" + "=" * 60)
    print("Métrica 3: fai_metric (compuesta, ponderada por campos)")
    print("=" * 60)
    run_evaluation(fai_metric, devset)


if __name__ == "__main__":
    main()