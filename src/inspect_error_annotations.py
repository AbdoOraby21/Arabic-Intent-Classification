import pandas as pd

df = pd.read_csv(
    "dataset/processed/validation_errors.csv",
    encoding="utf-8-sig"
)

columns = [
    "QuestionText",
    "Intent",
    "QuestionParticle",
    "QuestionParticleType",
    "QuestionType",
    "AnswerType",
    "Answer"
]

print(df[columns].to_string(index=False, max_colwidth=100))
