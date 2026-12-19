
from pathlib import Path
import json
import torch

PROJECT_ROOT = Path(__file__).resolve().parent.parent

DATASET_DIR = PROJECT_ROOT / "dataset"
SPLITS_DIR = DATASET_DIR / "splits"
MAPPINGS_DIR = DATASET_DIR / "mappings"
RESULTS_DIR = PROJECT_ROOT / "results" / "llm"

MODEL_NAME = "Qwen/Qwen3-0.6B"

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
TORCH_DTYPE = torch.float16 if DEVICE == "cuda" else torch.float32
DEVICE_MAP = "auto" if DEVICE == "cuda" else None

MAX_NEW_TOKENS = 128
DO_SAMPLE = False
ENABLE_THINKING = False

TRAIN_FILE = SPLITS_DIR / "train.csv"
VALIDATION_FILE = SPLITS_DIR / "validation.csv"
TEST_FILE = SPLITS_DIR / "test.csv"

INTENT_MAPPING_FILE = MAPPINGS_DIR / "intent_mapping.json"


def load_intent_mapping():
    with open(INTENT_MAPPING_FILE, "r", encoding="utf-8") as file:
        mapping = json.load(file)

    id_to_intent = mapping["id_to_intent"]

    intents = {
        int(class_id): details["arabic"]
        for class_id, details in id_to_intent.items()
    }

    if len(intents) != mapping["num_classes"]:
        raise ValueError("Intent mapping count mismatch.")

    if len(set(intents.values())) != len(intents):
        raise ValueError("Duplicate Arabic intent labels found.")

    return intents


def validate_environment():
    required_files = [
        TRAIN_FILE,
        VALIDATION_FILE,
        TEST_FILE,
        INTENT_MAPPING_FILE,
    ]

    missing = [str(path) for path in required_files if not path.exists()]

    if missing:
        raise FileNotFoundError("\n".join(missing))

    return True


if __name__ == "__main__":
    validate_environment()

    intents = load_intent_mapping()

    print("=" * 50)
    print("LLM CONFIGURATION")
    print("=" * 50)
    print("Model:", MODEL_NAME)
    print("Device:", DEVICE)
    print("GPU:", torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU")
    print("Number of intents:", len(intents))

    for class_id, intent in intents.items():
        print(f"{class_id}: {intent}")

    print("\nConfiguration validation passed.")
