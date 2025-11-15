[README_Version2.md](https://github.com/user-attachments/files/23563237/README_Version2.md)
```markdown
# Train script for Roboflow TF export (CSV labels)

What I changed:
- The dataset inspector now reads the annotations CSV (if present) and prints CSV columns and sample rows so you can see which columns contain the filename and label.
- The training script reads those CSVs for train/valid/test splits, builds tf.data pipelines from file paths + label indices, and trains a Keras CNN.
- The scripts aim to work with the Roboflow TF-style export folder (images + *_annotations.csv) that you have.

Quick run guide:
1. Create & activate a virtual environment (recommended).
2. Install dependencies:
   python -m pip install --upgrade pip
   python -m pip install -r requirements.txt

3. Inspect dataset (this helps confirm which CSV columns are present):
   python dataset_inspect_csv.py --data_dir ./FieldPlant.v2-plantdoctor.tensorflow

4. Train:
   python train_model_csv.py --data_dir ./FieldPlant.v2-plantdoctor.tensorflow --epochs 25 --batch_size 32

Notes:
- The inspector will print CSV columns and a small sample. If the automatic detection fails (it looks for columns named like "filename", "image", "label", "class"), it will fall back to using the first two CSV columns as filename and label — check the inspector output to be sure.
- The train script will attempt to locate image files by joining the filename from the CSV with the split folder. If your filenames in the CSV are already full paths, the script will use them too. If images are not found it will try a basename glob search.
- On macOS Apple Silicon ensure you installed tensorflow-macos + tensorflow-metal. Run the training script; it will print tf device info. You should see a GPU device when Metal is enabled.
- If you want transfer learning (EfficientNet/MobileNet) for better accuracy, tell me and I will provide a variant.

```
