import dspy
import mlflow

mlflow.dspy.autolog(log_traces=True)
dspy.tracing.configure(enabled=True)

with mlflow.start_run(run_name="eval-round-1"):
    evaluate(program, dev, metric=fai_metric, num_threads=8)