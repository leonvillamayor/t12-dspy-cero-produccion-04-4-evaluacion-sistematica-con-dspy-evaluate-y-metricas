# Convención típica
trainset = load_examples("train.jsonl")
devset   = load_examples("dev.jsonl")     # nunca tunees el prompt final con esto si ya lo usaste como devset durante optimize
testset  = load_examples("test.jsonl")    # sellado

# Evaluación honesta al final
final_score = dspy.Evaluate(devset=testset, metric=exact_match, num_threads=8)(program)