from dspy.evaluate.metrics import answer_passage_match

# F1 entre prediction.answer y example.response (token-level)
fai = answer_passage_match