from pathlib import Path
import pandas as pd


# ============================================================
# PATHS
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parent.parent

INPUT_FILE = (
    PROJECT_ROOT
    / "dataset"
    / "processed"
    / "aafaq_clean.csv"
)

OUTPUT_FILE = (
    PROJECT_ROOT
    / "dataset"
    / "processed"
    / "aafaq_clean_reviewed.csv"
)

QUALITY_REPORT_FILE = (
    PROJECT_ROOT
    / "dataset"
    / "reports"
    / "data_quality_notes.csv"
)


# ============================================================
# APPROVED LABEL CHANGES
# Total: 36
# ============================================================

CHANGES = {
    3732: ("معلوماتي", "ترتيب"),
    1423: ("معلوماتي", "رأي"),
    2725: ("معلوماتي", "تعريف"),
    1005: ("شرح", "اختيار"),
    1624: ("شرح", "اقتراح"),
    1769: ("شرح", "اقتراح"),
    2932: ("شرح", "تعريف"),
    3497: ("اقتراح", "معلوماتي"),
    3872: ("اقتراح", "تفسير"),
    3952: ("اقتراح", "تفسير"),
    530: ("تخطيط", "تنبؤ"),
    534: ("تخطيط", "معلوماتي"),
    554: ("تخطيط", "معلوماتي"),
    559: ("تخطيط", "معلوماتي"),
    546: ("تخطيط", "معلوماتي"),
    564: ("تخطيط", "معلوماتي"),
    575: ("تخطيط", "معلوماتي"),
    581: ("تخطيط", "معلوماتي"),
    2548: ("تعريف", "معلوماتي"),
    2714: ("تعريف", "معلوماتي"),
    4398: ("تنبؤ", "معلوماتي"),
    3572: ("شرح", "مقارنة"),
    147: ("رأي", "استدلال"),
    2680: ("معلوماتي", "تعريف"),
    2563: ("تعريف", "معلوماتي"),
    4369: ("مقارنة", "شرح"),
    123: ("رأي", "معلوماتي"),
    4304: ("معلوماتي", "تعريف"),

    # Additional approved decisions
    2603: ("مقارنة", "معلوماتي"),
    845: ("رأي", "معلوماتي"),
    2995: ("معلوماتي", "رأي"),
    146: ("رأي", "استدلال"),
    2444: ("معلوماتي", "ترتيب"),
    4341: ("شرح", "اقتراح"),
    5009: ("رأي", "اقتراح"),

    # Latest decision
    1713: ("شرح", "اقتراح"),
}


# ============================================================
# QUALITY NOTES
# ============================================================

QUALITY_NOTES = [
    (66, "حساب", "السؤال يحتاج إلى معطيات إضافية للوصول إلى إجابة حسابية دقيقة."),
    (32, "حساب", "السؤال يحتاج إلى معطيات إضافية للوصول إلى إجابة حسابية دقيقة."),
    (11, "حساب", "السؤال يحتاج إلى معطيات إضافية للوصول إلى إجابة حسابية دقيقة."),
    (31, "حساب", "السؤال يحتاج إلى معطيات إضافية للوصول إلى إجابة حسابية دقيقة."),
    (19, "حساب", "السؤال يحتاج إلى معطيات إضافية للوصول إلى إجابة حسابية دقيقة."),
    (3754, "حساب", "السؤال يحتاج إلى معطيات إضافية للوصول إلى إجابة حسابية دقيقة."),
    (3547, "حساب", "السؤال يحتاج إلى معطيات إضافية للوصول إلى إجابة حسابية دقيقة."),
    (965, "ترتيب", "الإجابة المسجلة غير مكتملة."),

    # Latest validation review
    (1039, "شرح", "صياغة خبرية وليست استفهامية. يُوصى بإعادة صياغة السؤال لتوضيح المطلوب."),
    (1050, "شرح", "صياغة خبرية وليست استفهامية. يُوصى بإعادة صياغة السؤال لتوضيح المطلوب."),
    (1009, "شرح", "صياغة خبرية وليست استفهامية. يُوصى بإعادة صياغة السؤال لتوضيح المطلوب."),
    (1035, "شرح", "صياغة خبرية وليست استفهامية. يُوصى بإعادة صياغة السؤال لتوضيح المطلوب."),
    (1020, "شرح", "صياغة خبرية وليست استفهامية. يُوصى بإعادة صياغة السؤال لتوضيح المطلوب."),
    (2996, "معلوماتي", "السؤال مبهم ويتعلق بمعرفة الشخص بتاريخ بلده. يُحتفظ بالتصنيف مع ملاحظة جودة."),
]


# ============================================================
# MAIN
# ============================================================

def main():

    print("=" * 65)
    print("APPLYING APPROVED DATASET REVIEW DECISIONS")
    print("=" * 65)

    if not INPUT_FILE.exists():
        raise FileNotFoundError(
            f"Input dataset not found: {INPUT_FILE}"
        )

    df = pd.read_csv(INPUT_FILE)

    required_columns = {
        "QuestionID",
        "QuestionText",
        "Intent",
    }

    missing_columns = required_columns - set(df.columns)

    if missing_columns:
        raise ValueError(
            f"Missing required columns: {missing_columns}"
        )

    if df["QuestionID"].duplicated().any():
        raise ValueError("Duplicate QuestionID detected.")

    df["QuestionID"] = pd.to_numeric(
        df["QuestionID"],
        errors="raise"
    ).astype(int)

    original_df = df.copy(deep=True)

    # --------------------------------------------------------
    # APPLY LABEL CHANGES
    # --------------------------------------------------------

    applied_changes = 0

    for question_id, (old_label, new_label) in CHANGES.items():

        matching_rows = df.index[
            df["QuestionID"] == question_id
        ].tolist()

        if len(matching_rows) != 1:
            raise ValueError(
                f"QuestionID {question_id}: "
                f"Expected exactly one row, found {len(matching_rows)}"
            )

        row_index = matching_rows[0]

        current_label = df.at[row_index, "Intent"]

        if current_label != old_label:
            raise ValueError(
                f"Label mismatch for QuestionID {question_id}. "
                f"Expected '{old_label}', found '{current_label}'."
            )

        df.at[row_index, "Intent"] = new_label

        applied_changes += 1

    # --------------------------------------------------------
    # VALIDATE REVIEWED DATASET
    # --------------------------------------------------------

    if len(df) != len(original_df):
        raise ValueError("Dataset row count changed unexpectedly.")

    if df["QuestionID"].duplicated().any():
        raise ValueError("Duplicate QuestionID after review.")

    if df["Intent"].isna().any():
        raise ValueError("Missing Intent labels detected.")

    if not df["QuestionID"].equals(original_df["QuestionID"]):
        raise ValueError("QuestionID order or values changed.")

    # --------------------------------------------------------
    # SAVE REVIEWED DATASET
    # --------------------------------------------------------

    OUTPUT_FILE.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    df.to_csv(
        OUTPUT_FILE,
        index=False,
        encoding="utf-8-sig"
    )

    # --------------------------------------------------------
    # SAVE QUALITY NOTES
    # --------------------------------------------------------

    QUALITY_REPORT_FILE.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    new_notes = pd.DataFrame(
        QUALITY_NOTES,
        columns=[
            "QuestionID",
            "Intent",
            "QualityNote",
        ]
    )

    if QUALITY_REPORT_FILE.exists():

        existing_notes = pd.read_csv(
            QUALITY_REPORT_FILE
        )

        combined_notes = pd.concat(
            [existing_notes, new_notes],
            ignore_index=True
        )

        combined_notes = combined_notes.drop_duplicates(
            subset=["QuestionID"],
            keep="last"
        )

    else:
        combined_notes = new_notes

    combined_notes.to_csv(
        QUALITY_REPORT_FILE,
        index=False,
        encoding="utf-8-sig"
    )

    # --------------------------------------------------------
    # FINAL REPORT
    # --------------------------------------------------------

    print("\nREVIEW SUMMARY")
    print("-" * 65)

    print(f"Original rows: {len(original_df)}")
    print(f"Reviewed rows: {len(df)}")
    print(f"Applied label changes: {applied_changes}")
    print(f"Quality notes in current review: {len(QUALITY_NOTES)}")
    print(f"Total quality notes saved: {len(combined_notes)}")

    print("\nUPDATED INTENT DISTRIBUTION")
    print("-" * 65)

    print(
        df["Intent"]
        .value_counts()
        .to_string()
    )

    print("\nOUTPUT FILES")
    print("-" * 65)

    print(f"Reviewed dataset: {OUTPUT_FILE}")
    print(f"Quality report: {QUALITY_REPORT_FILE}")

    print("\nOriginal dataset remains untouched.")

    print("\nREVIEW APPLICATION COMPLETED SUCCESSFULLY.")


if __name__ == "__main__":
    main()