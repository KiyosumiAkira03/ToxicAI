import os
import sys
import tkinter as tk
from tkinter import filedialog, messagebox, ttk
import pandas as pd
import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

BASE_DIR = (
    os.path.dirname(sys.executable)
    if getattr(sys, "frozen", False)
    else os.path.dirname(os.path.abspath(__file__))
)

MODELS = {
    "Model 1 - PhoBERT": os.path.join(BASE_DIR, "models", "model_1"),
    "Model 2 - BamiBERT": os.path.join(BASE_DIR, "models", "model_2"),
    "Model 3 - Vietnamese RoBERTa": os.path.join(BASE_DIR, "models", "model_3"),
}

def browse_excel():
    path = filedialog.askopenfilename(
        title="Select Excel Dataset",
        filetypes=[("Excel files", "*.xlsx *.xls")]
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

def predict_texts(model_dir, texts, batch_size=16):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    tokenizer = AutoTokenizer.from_pretrained(model_dir, local_files_only=True)
    model = AutoModelForSequenceClassification.from_pretrained(model_dir, local_files_only=True)
    model.to(device)
    model.eval()

    labels = []
    for i in range(0, len(texts), batch_size):
        batch = texts[i : i + batch_size]
        inputs = tokenizer(
            batch,
            padding=True,
            truncation=True,
            max_length=256,
            return_tensors="pt"
        ).to(device)

        with torch.no_grad():
            outputs = model(**inputs)
            pred_ids = torch.argmax(outputs.logits, dim=-1).cpu().tolist()

        # Map numeric IDs back to label names from config.json
        for pid in pred_ids:
            labels.append(model.config.id2label.get(pid, str(pid)))

    return labels

def run_classification():
    model_name = model_var.get()
    excel_path = file_var.get()
    text_col = col_var.get()

    if not excel_path or not os.path.exists(excel_path):
        messagebox.showwarning("Missing File", "Please select a valid Excel file.")
        return
    if not text_col:
        messagebox.showwarning("Missing Column", "Please choose the text column.")
        return

    model_dir = MODELS[model_name]
    if not os.path.isdir(model_dir):
        messagebox.showerror("Model Not Found", f"Expected model folder at:\n{model_dir}")
        return

    try:
        status_var.set("Running...")
        root.update_idletasks()

        df = pd.read_excel(excel_path)
        texts = df[text_col].fillna("").astype(str).tolist()
        df["predicted_label"] = predict_texts(model_dir, texts)

        base, ext = os.path.splitext(excel_path)
        out_path = f"{base}_classified{ext}"
        df.to_excel(out_path, index=False)

        status_var.set("Done!")
        messagebox.showinfo("Success", f"Saved classified dataset to:\n{out_path}")
    except Exception as e:
        status_var.set("Error")
        messagebox.showerror("Classification Failed", str(e))

root = tk.Tk()
root.title("Text Classifier")
root.geometry("460x260")
root.resizable(False, False)

model_var = tk.StringVar(value=list(MODELS.keys())[0])
file_var = tk.StringVar()
col_var = tk.StringVar()
status_var = tk.StringVar(value="Ready")

frame = ttk.Frame(root, padding=16)
frame.pack(fill="both", expand=True)

ttk.Label(frame, text="1. Select Model:").grid(row=0, column=0, sticky="w", pady=4)
ttk.Combobox(frame, textvariable=model_var, values=list(MODELS.keys()), state="readonly", width=36).grid(row=0, column=1, pady=4, sticky="w")

ttk.Label(frame, text="2. Excel File:").grid(row=1, column=0, sticky="w", pady=4)
file_row = ttk.Frame(frame)
file_row.grid(row=1, column=1, sticky="w", pady=4)
ttk.Entry(file_row, textvariable=file_var, width=28).pack(side="left")
ttk.Button(file_row, text="Browse", command=browse_excel).pack(side="left", padx=(4, 0))

ttk.Label(frame, text="3. Text Column:").grid(row=2, column=0, sticky="w", pady=4)
col_menu = ttk.Combobox(frame, textvariable=col_var, state="readonly", width=36)
col_menu.grid(row=2, column=1, pady=4, sticky="w")

ttk.Button(frame, text="Classify Dataset", command=run_classification).grid(row=3, column=0, columnspan=2, pady=18)
ttk.Label(frame, textvariable=status_var, foreground="gray").grid(row=4, column=0, columnspan=2)

root.mainloop()