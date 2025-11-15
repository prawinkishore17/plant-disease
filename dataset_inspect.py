#!/usr/bin/env python3
"""
dataset_inspect_csv.py

Inspect a Roboflow TF-style export where images are in:
  <dataset_root>/<split>/
and each split may contain an annotations CSV (e.g. _annotations.csv).

Usage:
  python dataset_inspect_csv.py --data_dir ./FieldPlant.v2-plantdoctor.tensorflow
"""
import os
import glob
import argparse
import csv
from pprint import pprint

try:
    import pandas as pd
    HAS_PANDAS = True
except Exception:
    HAS_PANDAS = False

FNAME_CANDIDATES = ['image', 'image_name', 'image_filename', 'filename', 'file', 'file_name', 'name']
LABEL_CANDIDATES = ['label', 'class', 'class_name', 'category', 'labels', 'annotation']

def find_annotation_csv(split_dir):
    # Common Roboflow name: _annotations.csv, but be flexible
    candidates = glob.glob(os.path.join(split_dir, "*annotations*.csv")) + \
                 glob.glob(os.path.join(split_dir, "*_annotations.csv")) + \
                 glob.glob(os.path.join(split_dir, "*labels*.csv")) + \
                 glob.glob(os.path.join(split_dir, "*.csv"))
    if not candidates:
        return None
    # Prefer file starting with '_' (Roboflow style)
    for c in candidates:
        if os.path.basename(c).startswith("_"):
            return c
    return candidates[0]

def try_get_columns_with_pandas(csv_path):
    df = pd.read_csv(csv_path)
    cols = list(df.columns)
    # Try find file and label columns
    fname_col = next((c for c in cols if c.lower() in FNAME_CANDIDATES), None)
    label_col = next((c for c in cols if c.lower() in LABEL_CANDIDATES), None)
    return df, cols, fname_col, label_col

def try_get_columns_with_csvmodule(csv_path, nrows=5):
    with open(csv_path, newline='', encoding='utf-8') as fh:
        reader = csv.reader(fh)
        rows = []
        for i, row in enumerate(reader):
            rows.append(row)
            if i >= nrows:
                break
    if not rows:
        return None, [], None, None
    header = rows[0]
    fname_col = next((c for c in header if c.lower() in FNAME_CANDIDATES), None)
    label_col = next((c for c in header if c.lower() in LABEL_CANDIDATES), None)
    examples = rows[1: min(len(rows)-1, nrows)]
    return rows, header, fname_col, label_col

def inspect_split(split_dir):
    print("\n===", os.path.basename(split_dir).upper(), "===")
    if not os.path.isdir(split_dir):
        print("  [WARN] split directory not found:", split_dir)
        return
    ann = find_annotation_csv(split_dir)
    image_files = [f for f in os.listdir(split_dir) if os.path.isfile(os.path.join(split_dir, f)) and not f.lower().endswith('.csv')]
    print("  Image files in folder:", len(image_files))
    if ann:
        print("  Found annotation CSV:", os.path.basename(ann))
        if HAS_PANDAS:
            try:
                df, cols, fname_col, label_col = try_get_columns_with_pandas(ann)
                print("  CSV columns:", cols)
                print("  Detected filename column:", fname_col)
                print("  Detected label column   :", label_col)
                print("  Sample rows:")
                print(df.head(6).to_string(index=False))
            except Exception as e:
                print("  Could not read CSV with pandas:", e)
        else:
            try:
                rows, header, fname_col, label_col = try_get_columns_with_csvmodule(ann)
                print("  CSV header:", header)
                print("  Detected filename column:", fname_col)
                print("  Detected label column   :", label_col)
                print("  Sample rows:")
                for r in rows[1:6]:
                    print("   ", r)
            except Exception as e:
                print("  Could not read CSV with csv module:", e)
    else:
        print("  No annotation CSV found in", split_dir)
        # Show first few image names
        print("  Sample images:", image_files[:10])

def inspect_dataset(root_dir):
    for split in ("train", "valid", "test"):
        inspect_split(os.path.join(root_dir, split))

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--data_dir", default="./FieldPlant.v2-plantdoctor.tensorflow", help="Path to Roboflow dataset root")
    args = parser.parse_args()
    print("Pandas available:", HAS_PANDAS)
    inspect_dataset(args.data_dir)