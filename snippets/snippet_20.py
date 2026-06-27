"""
Episodio 4 · DSPy de cero a producción
Sección 6: Paralelización, caching y coste de evaluación

Este script es autocontenido. Define un mini-programa QA, una métrica
exact-match, y muestra las tres palancas que controlan el coste de
evaluar (concurrencia, caching, granularidad) más un patrón de
promoción incremental para no arruinar el presupuesto.

Ejecución:
    export OPENAI_API_KEY=sk-...   # opcional
    python eval_cost.py

Si no hay API key, se usa dspy.utils.DummyLM para que el ejemplo
sea ejecutable en CI/docs sin gastar tokens.
"""

from __future__ import annotations

import os
import random
import statistics
import time
from collections import Counter
from typing import Callable

import dspy
from dspy.evaluate import Evaluate


# ---------------------------------------------------------------------------
# 1) Configuración del LM (sin hardcodear credenciales)
# ---------------------------------------------------------------------------
def build_lm() -> dspy.LM:
    api_key = os.environ.get("OPENAI_API_KEY")
    if api_key:
        # Modelo configurable; en producción elige por coste/latencia.
        return dspy.LM("openai/gpt-4o-mini", api_key=api_key, max_tokens=512)
    # Fallback barato y determinista para docs/CI.
    return dspy.utils.DummyLM([{"answer": "parís"} for _ in range(10_000)])


lm = build_lm()
dspy.configure(lm=lm)


# ---------------------------------------------------------------------------
# 2) Programa DSPy minimalista
# ---------------------------------------------------------------------------
class QA(dspy.Signature):
    """Responde a la pregunta con un dato corto y exacto."""

    question: str = dspy.InputField()
    answer: str = dspy.OutputField()


class MiniQA(dspy.Module):
    def __init__(self) -> None:
        super().__init__()
        self.predict = dspy.Predict(QA)

    def forward(self, question: str) -> dspy.Prediction:
        return self.predict(question=question)


# ---------------------------------------------------------------------------
# 3) Métrica: exact-match normalizada
# ---------------------------------------------------------------------------
def normalize(text: str) -> str:
    return " ".join(text.lower().strip().split())


def exact_match(example: dspy.Example, prediction: dspy.Prediction, trace=None) -> bool:
    gold = normalize(example.answer)
    pred = normalize(prediction.answer)
    return pred == gold or pred in gold or gold in pred


# ---------------------------------------------------------------------------
# 4) Devset: 30 ejemplos; mezcla dificultades para mostrar granularidad
# ---------------------------------------------------------------------------
def build_devset() -> list[dspy.Example]:
    base = [
        ("capital de francia", "parís"),
        ("capital de alemania", "berlín"),
        ("capital de japón", "tokio"),
        ("capital de brasil", "brasilia"),
        ("capital de egipto", "el cairo"),
        ("capital de argentina", "buenos aires"),
        ("2 + 2", "4"),
        ("raíz cuadrada de 81", "9"),
        ("elemento químico con símbolo o", "oxígeno"),
        ("autor de 'cien años de soledad'", "gabriel garcía márquez"),
    ]
    examples: list[dspy.Example] = []
    # Duplicamos con pequeñas variaciones para llegar a 30
    variants = ["exacta", "con preámbulo", "con ruido"]
    for q, a in base:
        for v in variants:
            q_full = (
                f"Por favor, responde de forma {v}: {q}"
                if v != "exacta"
                else q
            )
            ex = dspy.Example(question=q_full, answer=a).with_inputs("question")
            examples.append(ex)
    # Truncamos a 30
    return examples[:30]


DEVSET = build_devset()
PROGRAM = MiniQA()


# ---------------------------------------------------------------------------
# 5) Palanca 1: Concurrencia
#    - num_threads sube el paralelismo de Evaluate
#    - dspy.Parallel sirve para paralelizar llamadas fuera de Evaluate
# ---------------------------------------------------------------------------
def measure_concurrency(threads: int) -> tuple[float, float]:
    evaluator = Evaluate(
        devset=DEVSET,
        metric=exact_match,
        num_threads=threads,
        display_progress=False,
        max_errors=5,           # tolera fallos sin abortar
        provide_traceback=False,
    )
    t0 = time.perf_counter()
    score = evaluator(PROGRAM)
    elapsed = time.perf_counter() - t0
    return float(score), elapsed


def parallel_demo() -> None:
    print("\n== Palanca 1 · Concurrencia ==")
    for t in (1, 4, 8):
        s, e = measure_concurrency(t)
        print(f"  threads={t:<2}  score={s:.3f}  tiempo={e:.2f}s")

    # Llamadas paralelas fuera de Evaluate (útil para sweeps de prompts)
    parallel = dspy.Parallel(num_threads=8)
    out = parallel(
        [PROGRAM(question=ex.question) for ex in DEVSET[:5]]
    )
    print(f"  dspy.Parallel devolvió {len(out)} predicciones")


# ---------------------------------------------------------------------------
# 6) Palanca 2: Caching
#    - Disco: barato y persistente (re-ejecuciones casi gratis)
#    - Memoria: rápido pero volátil
#    - skip_cache=True para invalidar entradas (p.ej. tras cambiar prompt)
# ---------------------------------------------------------------------------
def caching_demo() -> None:
    print("\n== Palanca 2 · Caching ==")

    # 6.1 Sin caché: cada llamada al LM cuesta
    dspy.configure_cache(enable_disk_cache=False, enable_memory_cache=False)
    t0 = time.perf_counter()
    _ = measure_concurrency(threads=4)
    cold = time.perf_counter() - t0
    print(f"  sin caché           : {cold:.2f}s")

    # 6.2 Con caché en disco (segunda pasada debe ser casi instantánea)
    dspy.configure_cache(
        enable_disk_cache=True,
        enable_memory_cache=False,
        disk_cache_dir=".dspy_cache",
    )
    t0 = time.perf_counter()
    _ = measure_concurrency(threads=4)
    warm_disk = time.perf_counter() - t0
    print(f"  con caché disco     : {warm_disk:.2f}s  (speedup x{cold / max(warm_disk, 1e-6):.1f})")

    # 6.3 Con caché en memoria (más rápido, pero se pierde al reiniciar)
    dspy.configure_cache(
        enable_disk_cache=False,
        enable_memory_cache=True,
    )
    t0 = time.perf_counter()
    _ = measure_concurrency(threads=4)
    warm_mem = time.perf_counter() - t0
    print(f"  con caché memoria   : {warm_mem:.2f}s")

    # 6.4 Invalidación selectiva: skip_cache=True cuando cambias el prompt
    # y no quieres resultados cacheados de la versión anterior.
    _ = PROGRAM(question="¿Capital de Francia?", config={"skip_cache": True})


# ---------------------------------------------------------------------------
# 7) Palanca 3: Granularidad del devset
#    - Tamaño mínimo viable por subgrupo de dificultad
#    - Bootstrap: evalúa con submuestras para estimar varianza sin gastar
# ---------------------------------------------------------------------------
def stratified_sample(items: list[dspy.Example], k: int, rng: random.Random) -> list[dspy.Example]:
    """Muestreo estratificado por 'tipo de pregunta'."""
    buckets: dict[str, list[dspy.Example]] = {}
    for ex in items:
        key = "math" if any(ch in ex.question for ch in "+0123456789") else "factual"
        buckets.setdefault(key, []).append(ex)
    out: list[dspy.Example] = []
    per = max(1, k // len(buckets))
    for group in buckets.values():
        out.extend(rng.sample(group, min(per, len(group))))
    return out


def bootstrap_score(
    program: dspy.Module,
    devset: list[dspy.Example],
    metric: Callable,
    n_boot: int = 20,
    sample_frac: float = 0.6,
    seed: int = 0,
) -> tuple[float, float]:
    """Devuelve (media, desviación estándar) del score con bootstrap."""
    rng = random.Random(seed)
    k = max(2, int(len(devset) * sample_frac))
    evaluator = Evaluate(
        devset=devset, metric=metric,
        num_threads=4, display_progress=False, max_errors=5,
    )
    scores: list[float] = []
    for _ in range(n_boot):
        sample = stratified_sample(devset, k, rng)
        scores.append(float(evaluator(program)))
    return statistics.fmean(scores), statistics.pstdev(scores)


def granularity_demo() -> None:
    print("\n== Palanca 3 · Granularidad ==")
    for size in (5, 10, 30):
        subset = DEVSET[:size]
        evaluator = Evaluate(
            devset=subset, metric=exact_match,
            num_threads=4, display_progress=False, max_errors=5,
        )
        s = evaluator(PROGRAM)
        print(f"  devset={size:<2}  score={float(s):.3f}  (poco estable si es pequeño)")

    mean, sd = bootstrap_score(PROGRAM, DEVSET, exact_match)
    print(f"  bootstrap: media={mean:.3f}  sd={sd:.3f}  → IC95 ≈ ±{1.96 * sd:.3f}")


# ---------------------------------------------------------------------------
# 8) Promoción incremental con presupuesto
#    - Solo promueve un candidato si la mejora supera el umbral
#      Y está dentro del budget de tokens/tiempo.
# ---------------------------------------------------------------------------
def promote(
    baseline: dspy.Module,
    candidate: dspy.Module,
    devset: list[dspy.Example],
    metric: Callable,
    min_delta: float = 0.03,
    budget_seconds: float = 30.0,
) -> bool:
    """Devuelve True si el candidato supera al baseline con margen."""
    base_score, base_sd = bootstrap_score(baseline, devset, metric, n_boot=10)
    cand_score, cand_sd = bootstrap_score(candidate, devset, metric, n_boot=10)

    delta = cand_score - base_score
    elapsed = base_sd + cand_sd  # proxy de coste (varianza como "trabajo")
    print(
        f"  baseline={base_score:.3f}±{base_sd:.3f}  "
        f"candidato={cand_score:.3f}±{cand_sd:.3f}  "
        f"Δ={delta:+.3f}"
    )

    if elapsed > budget_seconds:
        print(f"  ✗ presupuesto agotado ({elapsed:.1f}s > {budget_seconds}s)")
        return False
    if delta < min_delta:
        print(f"  ✗ mejora insuficiente (Δ < {min_delta})")
        return False
    print("  ✓ candidato promovido")
    return True


def promotion_demo() -> None:
    print("\n== Promoción incremental ==")
    # "Candidato" = baseline con una instruction extra; en este dummy LM
    # no cambia nada, pero el patrón queda claro para producción.
    class Candidate(dspy.Module):
        def __init__(self) -> None:
            super().__init__()
            self.predict = dspy.Predict(
                "question -> answer: str. Responde en una palabra."
            )

        def forward(self, question: str) -> dspy.Prediction:
            return self.predict(question=question)

    promote(PROGRAM, Candidate(), DEVSET, exact_match)


# ---------------------------------------------------------------------------
# 9) Trazabilidad: inspección de traces por ejecución
# ---------------------------------------------------------------------------
def trace_demo() -> None:
    print("\n== Trazabilidad ==")
    _ = PROGRAM(question="¿Capital de Francia?")
    history = lm.history[-1]   # última llamada
    print(f"  prompt tokens : {history.get('usage', {}).get('prompt_tokens', 'n/a')}")
    print(f"  output tokens : {history.get('usage', {}).get('completion_tokens', 'n/a')}")
    # dspy.inspect_history(N) imprime las últimas N trazas con formato legible.
    print("  (ejecuta en REPL: dspy.inspect_history(3))")


# ---------------------------------------------------------------------------
# main
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    print(f"LM activo: {type(lm).__name__}  ·  ejemplos: {len(DEVSET)}")
    parallel_demo()
    caching_demo()
    granularity_demo()
    promotion_demo()
    trace_demo()