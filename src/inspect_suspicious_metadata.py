import pandas as pd

df = pd.read_csv(
    "dataset/processed/aafaq_clean.csv",
    encoding="utf-8-sig"
)

print("=" * 75)
print("SUSPICIOUS QUESTION PARTICLE EXAMPLES")
print("=" * 75)

targets = [
    ("رأي", "أعرب"),
    ("إعراب", "اعرب"),
    ("شرح", "عدد"),
    ("معلوماتي", "ما"),
]

for intent, particle in targets:
    subset = df[
        (df["Intent"] == intent) &
        (df["QuestionParticle"] == particle)
    ]

    print(f"\nIntent: {intent} | Particle: {particle}")
    print(f"Count: {len(subset)}")

    for _, row in subset.head(10).iterrows():
        print("Question:", row["QuestionText"])
        print("AnswerType:", row["AnswerType"])
        print("-" * 60)
