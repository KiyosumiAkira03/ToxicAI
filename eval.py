import pandas as pd
import torch
from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    f1_score,
)
from transformers import AutoModelForSequenceClassification, AutoTokenizer

# --- Configure these ---
MODEL_DIR = r"models\model_1"        # Path to your saved model folder
TEST_FILE = r"test.xlsx"     # Path to your labeled Excel (or .csv) file
TEXT_COL = "free_text"                    # Column name containing the input text
LABEL_COL = "label_id"                  # Column name containing the true labels
CONFIDENCE_THRESHOLD = 0.50          # Min probability; below this -> "UNCERTAIN"
BATCH_SIZE = 16
MAX_LENGTH = 256

# 1. Load dataset and drop rows without a true label
if TEST_FILE.lower().endswith(".csv"):
    df = pd.read_csv(TEST_FILE)
else:
    df = pd.read_excel(TEST_FILE)

before = len(df)
df = df.dropna(subset=[LABEL_COL]).copy()
dropped = before - len(df)
if dropped > 0:
    print(f"Dropped {dropped} row(s) with missing labels.\n")

texts = df[TEXT_COL].fillna("").astype(str).str.lower().tolist()
y_true = df[LABEL_COL].tolist()
use_numeric_labels = all(isinstance(x, (int, float)) for x in y_true)

# 2. Load saved model & tokenizer
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
tokenizer = AutoTokenizer.from_pretrained(MODEL_DIR, local_files_only=True)
model = AutoModelForSequenceClassification.from_pretrained(
    MODEL_DIR, local_files_only=True
)
model.to(device)
model.eval()

# 3. Predict with softmax probabilities and confidence threshold
y_pred = []
confidences = []

for i in range(0, len(texts), BATCH_SIZE):
    batch = texts[i : i + BATCH_SIZE]
    inputs = tokenizer(
        batch,
        padding=True,
        truncation=True,
        max_length=MAX_LENGTH,
        return_tensors="pt",
    ).to(device)

    with torch.no_grad():
        outputs = model(**inputs)
        probs = torch.softmax(outputs.logits, dim=-1)
        max_probs, pred_ids = torch.max(probs, dim=-1)

        max_probs = max_probs.cpu().tolist()
        pred_ids = pred_ids.cpu().tolist()

    for pid, prob in zip(pred_ids, max_probs):
        confidences.append(prob)
        if prob >= CONFIDENCE_THRESHOLD:
            if use_numeric_labels:
                y_pred.append(pid)
            else:
                y_pred.append(model.config.id2label.get(pid, str(pid)))
        else:
            y_pred.append("UNCERTAIN")

# 4. Split confident vs. UNCERTAIN rows
confident_idx = [i for i, p in enumerate(y_pred) if p != "UNCERTAIN"]
uncertain_count = len(y_pred) - len(confident_idx)
coverage = (len(confident_idx) / len(y_pred) * 100) if y_pred else 0.0

print(f"Confidence Threshold : {CONFIDENCE_THRESHOLD:.2f}")
print(f"Total Evaluated Rows : {len(y_pred)}")
print(f"Confident Rows       : {len(confident_idx)} ({coverage:.2f}%)")
print(f"UNCERTAIN Rows       : {uncertain_count} ({100 - coverage:.2f}%)\n")

# 5. Metrics on confident rows only (excluding UNCERTAIN)
if confident_idx:
    y_true_conf = [y_true[i] for i in confident_idx]
    y_pred_conf = [y_pred[i] for i in confident_idx]
    conf_labels = sorted(set(y_true_conf) | set(y_pred_conf), key=str)

    print("=== Classification Report (Confident Rows Only) ===")
    print(
        classification_report(
            y_true_conf, y_pred_conf, labels=conf_labels, digits=4, zero_division=0
        )
    )

    macro_f1 = f1_score(y_true_conf, y_pred_conf, average="macro", zero_division=0)
    weighted_f1 = f1_score(
        y_true_conf, y_pred_conf, average="weighted", zero_division=0
    )
    print(f"Macro F1-score (confident)   : {macro_f1:.4f}")
    print(f"Weighted F1-score (confident): {weighted_f1:.4f}\n")

    print("=== Confusion Matrix (Confident Rows: rows = True, cols = Predicted) ===")
    cm_conf = confusion_matrix(y_true_conf, y_pred_conf, labels=conf_labels)
    cm_conf_df = pd.DataFrame(
        cm_conf,
        index=[f"True_{l}" for l in conf_labels],
        columns=[f"Pred_{l}" for l in conf_labels],
    )
    print(cm_conf_df.to_string(), "\n")
else:
    print("No rows met the confidence threshold. Try lowering CONFIDENCE_THRESHOLD.\n")

# 6. Full confusion matrix showing where UNCERTAIN rows came from
true_labels = sorted(set(y_true), key=str)
pred_labels_full = [str(p) for p in y_pred]
true_labels_full = [str(t) for t in y_true]
all_cols = sorted(set(pred_labels_full) | set(true_labels_full))

print("=== Full Confusion Matrix (Including UNCERTAIN) ===")
cm_full = confusion_matrix(true_labels_full, pred_labels_full, labels=all_cols)
cm_full_df = pd.DataFrame(
    cm_full,
    index=[f"True_{l}" for l in all_cols],
    columns=[f"Pred_{l}" for l in all_cols],
)
# Drop the empty True_UNCERTAIN row since UNCERTAIN is only a predicted label
if "True_UNCERTAIN" in cm_full_df.index:
    cm_full_df = cm_full_df.drop(index="True_UNCERTAIN")
print(cm_full_df.to_string())