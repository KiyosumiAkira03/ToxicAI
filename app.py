import difflib
import os
import re
import tkinter as tk
from tkinter import filedialog, messagebox, ttk
import pandas as pd
import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

MODELS = {
    "Model 1": os.path.join(BASE_DIR, "models", "model_1"),
    "Model 2": os.path.join(BASE_DIR, "models", "model_2"),
    "Model 3": os.path.join(BASE_DIR, "models", "model_3"),
}

# Adjust between 0.0 and 1.0 (higher = stricter typo matching)
FUZZY_THRESHOLD = 0.80

# Minimum probability required to assign a label; otherwise "UNCERTAIN"
CONFIDENCE_THRESHOLD = 0.70


def load_keyword_map(txt_path):
    """Reads a keywords.txt file grouped by 'endterm' into (variant, target) pairs."""
    if not txt_path or not os.path.exists(txt_path):
        return []

    pairs = []
    current_group = []

    with open(txt_path, "r", encoding="utf-8") as f:
        for raw_line in f:
            line = raw_line.strip()
            if not line:
                continue

            if line.lower() == "endterm":
                if len(current_group) >= 2:
                    target = current_group[0]
                    for variant in current_group[1:]:
                        pairs.append((variant, target))
                current_group = []
            else:
                current_group.append(line)

    # Handle final group if 'endterm' was omitted at the end of the file
    if len(current_group) >= 2:
        target = current_group[0]
        for variant in current_group[1:]:
            pairs.append((variant, target))

    # Longest variants first so multi-word phrases match before shorter substrings
    pairs.sort(key=lambda item: len(item[0]), reverse=True)
    return pairs


def fuzzy_replace_word(word, single_word_variants, protected_words, threshold):
    """Replaces a single word if it closely matches a single-word variant."""
    lower = word.lower()
    if len(lower) < 3 or lower in protected_words:
        return word

    best_target = None
    best_ratio = 0.0

    for variant_lower, target in single_word_variants:
        # Skip comparing words of wildly different lengths for speed
        if abs(len(lower) - len(variant_lower)) > 2:
            continue
        ratio = difflib.SequenceMatcher(None, lower, variant_lower).ratio()
        if ratio > best_ratio:
            best_ratio = ratio
            best_target = target

    if best_target and best_ratio >= threshold:
        return best_target
    return word


def preprocess_texts(texts, keyword_pairs, threshold=FUZZY_THRESHOLD):
    """Applies lowercasing, exact phrase/word replacement, and fuzzy typo matching."""
    texts = [t.lower() for t in texts]
    if not keyword_pairs:
        return texts
    """Applies exact phrase/word replacement followed by fuzzy typo matching."""
    if not keyword_pairs:
        return texts

    lookup = {variant.lower(): target for variant, target in keyword_pairs}
    exact_pattern = re.compile(
        r"\b(" + "|".join(re.escape(variant) for variant, _ in keyword_pairs) + r")\b",
        flags=re.IGNORECASE,
    )

    # Single-word variants (length >= 3) eligible for fuzzy typo matching
    single_word_variants = [
        (variant.lower(), target)
        for variant, target in keyword_pairs
        if " " not in variant and len(variant) >= 3
    ]

    # Protect words that already appear inside canonical target phrases
    protected_words = set()
    for _, target in keyword_pairs:
        for w in re.findall(r"\b\w+\b", target.lower()):
            protected_words.add(w)

    token_pattern = re.compile(r"\b\w+\b")
    processed = []

    for text in texts:
        # Pass 1: exact alias & multi-word phrase replacement
        replaced_placeholders = {}

        def exact_sub(match):
            key = f"__KWPH_{len(replaced_placeholders)}__"
            replaced_placeholders[key] = lookup[match.group(0).lower()]
            return key

        temp = exact_pattern.sub(exact_sub, text)

        # Pass 2: fuzzy typo replacement on remaining words
        if single_word_variants and threshold > 0:
            temp = token_pattern.sub(
                lambda m: m.group(0)
                if m.group(0).startswith("__KWPH_")
                else fuzzy_replace_word(
                    m.group(0), single_word_variants, protected_words, threshold
                ),
                temp,
            )

        # Restore exact-match replacements
        for key, target in replaced_placeholders.items():
            temp = temp.replace(key, target)

        processed.append(temp.lower())

    return processed


def browse_excel():
    path = filedialog.askopenfilename(
        title="Select Excel Dataset",
        filetypes=[("Excel files", "*.xlsx *.xls")],
    )
    if path:
        file_var.set(path)
        try:
            cols = pd.read_excel(path, nrows=0).columns.tolist()
            col_menu["values"] = cols
            if cols:
                col_var.set(cols[0])
        except Exception as e:
            messagebox.showerror("Error", f"Could not read Excel headers:\n{e}")


def browse_keywords():
    path = filedialog.askopenfilename(
        title="Select Keyword Filter (.txt)",
        filetypes=[("Text files", "*.txt")],
    )
    if path:
        kw_var.set(path)


def predict_texts(model_dir, texts, conf_threshold=CONFIDENCE_THRESHOLD, batch_size=16):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    tokenizer = AutoTokenizer.from_pretrained(model_dir, local_files_only=True)
    model = AutoModelForSequenceClassification.from_pretrained(
        model_dir, local_files_only=True
    )
    model.to(device)
    model.eval()

    labels = []
    confidences = []

    for i in range(0, len(texts), batch_size):
        batch = texts[i : i + batch_size]
        inputs = tokenizer(
            batch,
            padding=True,
            truncation=True,
            max_length=256,
            return_tensors="pt",
        ).to(device)

        with torch.no_grad():
            outputs = model(**inputs)
            probs = torch.softmax(outputs.logits, dim=-1)
            max_probs, pred_ids = torch.max(probs, dim=-1)

            max_probs = max_probs.cpu().tolist()
            pred_ids = pred_ids.cpu().tolist()

        for pid, prob in zip(pred_ids, max_probs):
            confidences.append(round(prob, 4))
            if prob >= conf_threshold:
                labels.append(model.config.id2label.get(pid, str(pid)))
            else:
                labels.append("UNCERTAIN")

    return labels, confidences


def run_classification():
    model_name = model_var.get()
    excel_path = file_var.get().strip()
    text_col = col_var.get().strip()
    kw_path = kw_var.get().strip()

    if not excel_path or not os.path.exists(excel_path):
        messagebox.showwarning("Missing File", "Please select a valid Excel file.")
        return
    if not text_col:
        messagebox.showwarning("Missing Column", "Please choose the text column.")
        return

    model_dir = MODELS[model_name]
    if not os.path.isdir(model_dir):
        messagebox.showerror(
            "Model Not Found", f"Expected model folder at:\n{model_dir}"
        )
        return

    try:
        fuzzy_threshold = float(fuzzy_var.get())
        if not (0.0 <= fuzzy_threshold <= 1.0):
            raise ValueError
    except ValueError:
        messagebox.showwarning(
            "Invalid Threshold", "Fuzzy threshold must be a number between 0.0 and 1.0."
        )
        return

    try:
        conf_threshold = float(conf_var.get())
        if not (0.0 <= conf_threshold <= 1.0):
            raise ValueError
    except ValueError:
        messagebox.showwarning(
            "Invalid Threshold",
            "Confidence threshold must be a number between 0.0 and 1.0.",
        )
        return

    try:
        df = pd.read_excel(excel_path)
        texts = df[text_col].fillna("").astype(str).tolist()

        if kw_path:
            if not os.path.exists(kw_path):
                messagebox.showerror(
                    "File Not Found", f"Keyword file not found:\n{kw_path}"
                )
                return
            status_var.set("Preprocessing keywords (exact + fuzzy)...")
            root.update_idletasks()
            kw_pairs = load_keyword_map(kw_path)
            texts = preprocess_texts(texts, kw_pairs, threshold=fuzzy_threshold)
            df["preprocessed_text"] = texts

        status_var.set("Loading model and classifying (may take a moment)...")
        root.update_idletasks()
        labels, confidences = predict_texts(
            model_dir, texts, conf_threshold=conf_threshold
        )
        df["predicted_label"] = labels
        df["confidence"] = confidences

        base, ext = os.path.splitext(excel_path)
        out_path = f"{base}_classified{ext}"
        df.to_excel(out_path, index=False)

        status_var.set("Done!")
        messagebox.showinfo("Success", f"Saved classified dataset to:\n{out_path}")
    except Exception as e:
        status_var.set("Error")
        messagebox.showerror("Classification Failed", str(e))


# --- GUI Setup ---
root = tk.Tk()
root.title("Text Classifier")
root.geometry("480x360")
root.resizable(False, False)

default_kw = os.path.join(BASE_DIR, "keywords.txt")

model_var = tk.StringVar(value=list(MODELS.keys())[0])
file_var = tk.StringVar()
col_var = tk.StringVar()
kw_var = tk.StringVar(value=default_kw if os.path.exists(default_kw) else "")
fuzzy_var = tk.StringVar(value=str(FUZZY_THRESHOLD))
conf_var = tk.StringVar(value=str(CONFIDENCE_THRESHOLD))
status_var = tk.StringVar(value="Ready")

frame = ttk.Frame(root, padding=16)
frame.pack(fill="both", expand=True)

ttk.Label(frame, text="1. Select Model:").grid(row=0, column=0, sticky="w", pady=4)
ttk.Combobox(
    frame, textvariable=model_var, values=list(MODELS.keys()), state="readonly", width=36
).grid(row=0, column=1, pady=4, sticky="w")

ttk.Label(frame, text="2. Excel File:").grid(row=1, column=0, sticky="w", pady=4)
file_row = ttk.Frame(frame)
file_row.grid(row=1, column=1, sticky="w", pady=4)
ttk.Entry(file_row, textvariable=file_var, width=28).pack(side="left")
ttk.Button(file_row, text="Browse", command=browse_excel).pack(side="left", padx=(4, 0))

ttk.Label(frame, text="3. Text Column:").grid(row=2, column=0, sticky="w", pady=4)
col_menu = ttk.Combobox(frame, textvariable=col_var, state="readonly", width=36)
col_menu.grid(row=2, column=1, pady=4, sticky="w")

ttk.Label(frame, text="4. Keywords (.txt):").grid(row=3, column=0, sticky="w", pady=4)
kw_row = ttk.Frame(frame)
kw_row.grid(row=3, column=1, sticky="w", pady=4)
ttk.Entry(kw_row, textvariable=kw_var, width=28).pack(side="left")
ttk.Button(kw_row, text="Browse", command=browse_keywords).pack(side="left", padx=(4, 0))

ttk.Label(frame, text="5. Fuzzy Threshold:").grid(row=4, column=0, sticky="w", pady=4)
fuzzy_row = ttk.Frame(frame)
fuzzy_row.grid(row=4, column=1, sticky="w", pady=4)
ttk.Entry(fuzzy_row, textvariable=fuzzy_var, width=8).pack(side="left")
ttk.Label(fuzzy_row, text="(0.0–1.0, higher = stricter)", foreground="gray").pack(
    side="left", padx=(6, 0)
)

ttk.Label(frame, text="6. Conf. Threshold:").grid(row=5, column=0, sticky="w", pady=4)
conf_row = ttk.Frame(frame)
conf_row.grid(row=5, column=1, sticky="w", pady=4)
ttk.Entry(conf_row, textvariable=conf_var, width=8).pack(side="left")
ttk.Label(conf_row, text="(below = UNCERTAIN)", foreground="gray").pack(
    side="left", padx=(6, 0)
)

ttk.Button(frame, text="Run", command=run_classification).grid(
    row=6, column=0, columnspan=2, pady=18
)
ttk.Label(frame, textvariable=status_var, foreground="gray").grid(
    row=7, column=0, columnspan=2
)

root.mainloop()