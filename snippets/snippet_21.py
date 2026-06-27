import pandas as pd

result = evaluate(
    program,
    devset=dev,
    metric=fai_metric,
    num_threads=8,
    provide_traceback=True,
    return_outputs=True,
    display_table=False,  # off en CI; lo activas localmente
)
df = pd.DataFrame(result.outputs)            # predictions por ejemplo
df["example_id"] = [ex.example_id for ex in result.devset]
df["score"] = result.scores                  # por fila, no solo el promedio
df["failure"] = df["score"] < 1.0

fails = df[df["failure"]].copy()
fails.head(20).to_csv("failures_round1.csv", index=False)