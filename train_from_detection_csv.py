#!/usr/bin/env python3
"""
train_from_detection_csv.py

Updated to:
- Filter missing image files BEFORE building label->index mapping (prevents mismatches in classification_report).
- Save .keras archive and attempt SavedModel export by re-loading the .keras file (workaround for export errors).
- Safer file lookup and clearer logging.
"""
from __future__ import annotations
import os
import glob
import argparse
import datetime
import itertools
from collections import Counter
import numpy as np
import matplotlib.pyplot as plt
from sklearn.metrics import classification_report, confusion_matrix

import tensorflow as tf
AUTOTUNE = tf.data.AUTOTUNE

try:
    import pandas as pd
    HAS_PANDAS = True
except Exception:
    HAS_PANDAS = False

CAND_FNAME = ['image', 'image_name', 'image_filename', 'filename', 'file', 'file_name', 'name']
CAND_LABEL = ['label', 'class', 'class_name', 'category', 'labels', 'annotation']


# -------------------------
# CSV & aggregation helpers
# -------------------------
def find_annotation_csv(split_dir: str):
    if not os.path.isdir(split_dir):
        return None
    patterns = ["*_annotations.csv", "*annotations*.csv", "*labels*.csv", "*.csv"]
    for p in patterns:
        found = glob.glob(os.path.join(split_dir, p))
        if found:
            for f in found:
                if os.path.basename(f).startswith("_"):
                    return f
            return found[0]
    return None


def read_annotations(ann_path: str):
    if not HAS_PANDAS:
        raise SystemExit("pandas is required. Install with: pip install pandas")
    df = pd.read_csv(ann_path)
    cols = list(df.columns)
    fname = next((c for c in cols if c.lower() in CAND_FNAME), cols[0])
    label = next((c for c in cols if c.lower() in CAND_LABEL), None)
    if label is None:
        for c in cols:
            if c != fname and df[c].dtype == object:
                label = c
                break
    mapping = {}
    for col in cols:
        low = col.lower()
        if low in ('xmin', 'x_min'):
            mapping[col] = 'xmin'
        if low in ('ymin', 'y_min'):
            mapping[col] = 'ymin'
        if low in ('xmax', 'x_max'):
            mapping[col] = 'xmax'
        if low in ('ymax', 'y_max'):
            mapping[col] = 'ymax'
    if mapping:
        df = df.rename(columns=mapping)
    df = df.rename(columns={fname: 'filename', label: 'label'})
    return df


def aggregate(df, method: str = 'largest'):
    grouped = df.groupby('filename')
    out = {}
    for fn, g in grouped:
        if method == 'first':
            out[fn] = g['label'].iloc[0]
        elif method == 'majority':
            out[fn] = Counter(g['label'].tolist()).most_common(1)[0][0]
        elif method == 'multilabel':
            out[fn] = sorted(list(set(g['label'].tolist())))
        else:  # largest
            if {'xmin', 'ymin', 'xmax', 'ymax'}.issubset(g.columns):
                areas = (g['xmax'] - g['xmin']).clip(lower=0) * (g['ymax'] - g['ymin']).clip(lower=0)
                idx = areas.idxmax()
                out[fn] = g.loc[idx, 'label']
            else:
                out[fn] = g['label'].iloc[0]
    return out


def build_file_label_lists(data_dir: str, split: str, agg_method: str):
    split_dir = os.path.join(data_dir, split)
    ann = find_annotation_csv(split_dir)
    if ann is None:
        filepaths, labels = [], []
        if not os.path.isdir(split_dir):
            return [], []
        for cls in sorted(os.listdir(split_dir)):
            cls_dir = os.path.join(split_dir, cls)
            if os.path.isdir(cls_dir):
                for f in os.listdir(cls_dir):
                    fp = os.path.join(cls_dir, f)
                    if os.path.isfile(fp):
                        filepaths.append(fp)
                        labels.append(cls)
        return filepaths, labels
    df = read_annotations(ann)
    agg = aggregate(df, method=agg_method)
    filepaths = []
    labels = []
    for fn, lab in agg.items():
        candidate1 = os.path.join(split_dir, fn)
        candidate2 = os.path.join(split_dir, os.path.basename(fn))
        if os.path.isfile(candidate1):
            filepaths.append(candidate1)
        elif os.path.isfile(candidate2):
            filepaths.append(candidate2)
        else:
            found = glob.glob(os.path.join(split_dir, "**", os.path.basename(fn)), recursive=True)
            if found:
                filepaths.append(found[0])
            else:
                # keep expected path; we'll filter later
                filepaths.append(candidate1)
        labels.append(lab)
    return filepaths, labels


# -------------------------
# Filter then build mapping (fixes mismatch)
# -------------------------
def filter_existing_pairs(files, labels):
    filtered_files = []
    filtered_labels = []
    for f, l in zip(files, labels):
        if os.path.isfile(f):
            filtered_files.append(f)
            filtered_labels.append(l)
        else:
            # try a recursive basename search once
            found = glob.glob(os.path.join(os.path.dirname(f), "**", os.path.basename(f)), recursive=True)
            if found:
                filtered_files.append(found[0])
                filtered_labels.append(l)
            else:
                # skip missing file silently but log occasionally
                pass
    return filtered_files, filtered_labels


def prepare_datasets(data_dir: str, img_size: int = 224, batch_size: int = 32, agg_method: str = 'largest', cache: bool = False):
    # get raw lists (may contain non-existent paths)
    train_files_raw, train_labels_raw = build_file_label_lists(data_dir, "train", agg_method)
    val_files_raw, val_labels_raw = build_file_label_lists(data_dir, "valid", agg_method)
    test_files_raw, test_labels_raw = build_file_label_lists(data_dir, "test", agg_method)

    # filter missing files BEFORE computing label mapping -> prevents mismatches
    train_files, train_labels = filter_existing_pairs(train_files_raw, train_labels_raw)
    val_files, val_labels = filter_existing_pairs(val_files_raw, val_labels_raw)
    test_files, test_labels = filter_existing_pairs(test_files_raw, test_labels_raw)

    print(f"Found files - train: {len(train_files)}, valid: {len(val_files)}, test: {len(test_files)}")

    # Build label mapping from filtered labels only
    all_label_values = list(dict.fromkeys(train_labels + val_labels + test_labels))
    classes = sorted(set([l for item in all_label_values for l in (item if isinstance(item, list) else [item])]))
    label_to_idx = {lab: i for i, lab in enumerate(classes)}
    idx_to_label = {i: l for l, i in label_to_idx.items()}
    multilabel = any(isinstance(x, list) for x in (train_labels + val_labels + test_labels))
    print("Detected classes (from existing files):", label_to_idx)
    print("Multilabel mode:", multilabel)

    def convert_labels(label_list):
        if multilabel:
            ys = []
            for lbl in label_list:
                vec = np.zeros(len(classes), dtype=np.float32)
                if isinstance(lbl, list):
                    for l in lbl:
                        vec[label_to_idx[l]] = 1.0
                else:
                    vec[label_to_idx[lbl]] = 1.0
                ys.append(vec)
            return np.stack(ys) if ys else np.zeros((0, len(classes)), dtype=np.float32)
        else:
            return np.array([label_to_idx[l] for l in label_list], dtype=np.int32)

    y_train = convert_labels(train_labels)
    y_val = convert_labels(val_labels)
    y_test = convert_labels(test_labels)

    def make_dataset(file_list, y_array, shuffle=False):
        files_ds = tf.data.Dataset.from_tensor_slices(file_list)
        if shuffle:
            files_ds = files_ds.shuffle(buffer_size=max(1024, len(file_list)))
        def _load(path):
            img = tf.io.read_file(path)
            img = tf.image.decode_jpeg(img, channels=3)
            img = tf.image.convert_image_dtype(img, tf.float32)
            img = tf.image.resize(img, [img_size, img_size])
            return img
        ds = files_ds.map(lambda p: _load(p), num_parallel_calls=AUTOTUNE)
        if y_array.size != 0:
            labels_ds = tf.data.Dataset.from_tensor_slices(y_array)
            ds = tf.data.Dataset.zip((ds, labels_ds))
        else:
            ds = ds.map(lambda x: (x, tf.constant(-1, dtype=tf.int32)))
        if cache:
            ds = ds.cache()
        ds = ds.batch(batch_size).prefetch(AUTOTUNE)
        return ds

    train_ds = make_dataset(train_files, y_train, shuffle=True)
    val_ds = make_dataset(val_files, y_val, shuffle=False)
    test_ds = make_dataset(test_files, y_test, shuffle=False)

    return train_ds, val_ds, test_ds, idx_to_label, multilabel


# -------------------------
# Model / training / plotting
# -------------------------
def get_augmentation_layer(img_size=(224, 224)):
    return tf.keras.Sequential([
        tf.keras.layers.RandomFlip("horizontal"),
        tf.keras.layers.RandomRotation(0.08),
        tf.keras.layers.RandomZoom(0.08),
        tf.keras.layers.RandomContrast(0.06),
    ], name="data_augmentation")


def build_model(input_shape=(224, 224, 3), num_classes=2, multilabel=False, dropout_rate=0.3):
    inputs = tf.keras.Input(shape=input_shape)
    x = get_augmentation_layer(input_shape[:2])(inputs)
    x = tf.keras.layers.Rescaling(1.0)(x)
    for filters in [32, 64, 128]:
        x = tf.keras.layers.Conv2D(filters, 3, padding='same', activation=None)(x)
        x = tf.keras.layers.BatchNormalization()(x)
        x = tf.keras.layers.ReLU()(x)
        x = tf.keras.layers.MaxPooling2D(2)(x)
        x = tf.keras.layers.Dropout(dropout_rate * 0.3)(x)
    x = tf.keras.layers.Conv2D(256, 3, padding='same', activation=None)(x)
    x = tf.keras.layers.BatchNormalization()(x)
    x = tf.keras.layers.ReLU()(x)
    x = tf.keras.layers.GlobalAveragePooling2D()(x)
    x = tf.keras.layers.Dropout(dropout_rate)(x)
    if multilabel:
        outputs = tf.keras.layers.Dense(num_classes, activation='sigmoid')(x)
    else:
        outputs = tf.keras.layers.Dense(num_classes, activation='softmax')(x)
    model = tf.keras.Model(inputs, outputs, name="plant_disease_from_detection_csv")
    return model


def plot_history(history, out_dir: str):
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    axes[0].plot(history.history.get('accuracy', []), label='train_acc')
    axes[0].plot(history.history.get('val_accuracy', []), label='val_acc')
    axes[0].set_title('Accuracy')
    axes[0].legend()
    axes[1].plot(history.history.get('loss', []), label='train_loss')
    axes[1].plot(history.history.get('val_loss', []), label='val_loss')
    axes[1].set_title('Loss')
    axes[1].legend()
    plt.tight_layout()
    os.makedirs(out_dir, exist_ok=True)
    plt.savefig(os.path.join(out_dir, "training_plots.png"))
    plt.close()


def plot_confusion_matrix(cm, class_names, out_path):
    plt.figure(figsize=(8, 6))
    plt.imshow(cm, interpolation='nearest', cmap=plt.cm.Blues)
    plt.title('Confusion matrix')
    plt.colorbar()
    ticks = np.arange(len(class_names))
    plt.xticks(ticks, class_names, rotation=45)
    plt.yticks(ticks, class_names)
    thresh = cm.max() / 2. if cm.size else 1.0
    for i, j in itertools.product(range(cm.shape[0]), range(cm.shape[1])):
        plt.text(j, i, format(int(cm[i, j]), 'd'),
                 horizontalalignment="center",
                 color="white" if cm[i, j] > thresh else "black")
    plt.ylabel('True label')
    plt.xlabel('Predicted label')
    plt.tight_layout()
    plt.savefig(out_path)
    plt.close()


def print_device_info():
    print("TensorFlow version:", tf.__version__)
    physical = tf.config.list_physical_devices()
    print("All physical devices:", physical)
    gpus = tf.config.list_physical_devices('GPU')
    print("Physical GPUs:", gpus)
    try:
        logical_gpus = tf.config.list_logical_devices('GPU')
    except Exception:
        logical_gpus = []
    print("Logical GPUs:", logical_gpus)
    if not gpus:
        print("\n[WARNING] No GPU device detected by TensorFlow. Training will run on CPU.")
        print("If on macOS Apple Silicon (M1/M2) install in the active env:")
        print("  python -m pip install tensorflow-macos tensorflow-metal")
    else:
        print("GPU detected: TensorFlow may use the MPS/Metal device for compute.")


def main(args):
    print_device_info()

    if args.mixed_precision:
        try:
            from tensorflow.keras import mixed_precision
            mixed_precision.set_global_policy('mixed_float16')
            print("[INFO] Mixed precision enabled (mixed_float16).")
        except Exception as e:
            print("[WARN] Could not enable mixed precision:", e)

    if not HAS_PANDAS:
        raise SystemExit("pandas is required. pip install pandas")

    train_ds, val_ds, test_ds, idx_to_label, multilabel = prepare_datasets(
        args.data_dir, img_size=args.img_size, batch_size=args.batch_size, agg_method=args.agg_method, cache=args.cache
    )

    num_classes = len(idx_to_label)
    if num_classes == 0:
        raise SystemExit("No classes detected. Inspect your CSVs or run the aggregate inspector.")

    model = build_model(input_shape=(args.img_size, args.img_size, 3),
                        num_classes=num_classes, multilabel=multilabel, dropout_rate=args.dropout)

    if multilabel:
        loss = tf.keras.losses.BinaryCrossentropy()
        metrics = [tf.keras.metrics.BinaryAccuracy(name='binary_accuracy'), tf.keras.metrics.AUC(name='auc')]
        monitor_metric = 'val_binary_accuracy'
    else:
        loss = tf.keras.losses.SparseCategoricalCrossentropy()
        metrics = ['accuracy']
        monitor_metric = 'val_accuracy'

    model.compile(optimizer=tf.keras.optimizers.Adam(learning_rate=args.lr), loss=loss, metrics=metrics)
    model.summary()

    timestamp = datetime.datetime.now().strftime("%Y%m%d-%H%M%S")
    out_dir = os.path.join(args.output_dir, timestamp)
    os.makedirs(out_dir, exist_ok=True)

    ckpt_file = os.path.join(out_dir, "best_model.keras")
    callbacks = [
        tf.keras.callbacks.ModelCheckpoint(ckpt_file, monitor=monitor_metric, save_best_only=True, verbose=1),
        tf.keras.callbacks.EarlyStopping(monitor=monitor_metric, patience=args.patience, restore_best_weights=True, verbose=1),
        tf.keras.callbacks.ReduceLROnPlateau(monitor='val_loss', factor=0.5, patience=3, min_lr=1e-6, verbose=1)
    ]

    history = model.fit(train_ds, validation_data=val_ds, epochs=args.epochs, callbacks=callbacks)

    # Save final model (.keras) and attempt SavedModel via re-loading
    try:
        model_file = os.path.join(out_dir, "model.keras")
        model.save(model_file)
        print("Saved Keras model to", model_file)
    except Exception as e:
        print("[ERROR] model.save(.keras) failed:", e)
        model_file = None

    if model_file:
        # Try re-loading and exporting SavedModel (sometimes succeeds where direct tf.saved_model.save fails)
        try:
            loaded = tf.keras.models.load_model(model_file)
            savedmodel_dir = os.path.join(out_dir, "saved_model")
            loaded.save(savedmodel_dir, save_format='tf')
            print("Exported SavedModel to", savedmodel_dir)
        except Exception as e:
            print("[ERROR] Exporting SavedModel via loaded Keras model failed:", e)
            # leave as-is; user still has model.keras

    # Plot history
    try:
        plot_history(history, out_dir)
    except Exception as e:
        print("[WARN] plotting history failed:", e)

    # Evaluate on test set (single-label only)
    if not multilabel:
        y_true = []
        y_pred = []
        for batch_images, batch_labels in test_ds.unbatch().batch(1024):
            preds = model.predict(batch_images, batch_size=128)
            y_pred_batch = np.argmax(preds, axis=1)
            y_true.append(batch_labels.numpy())
            y_pred.append(y_pred_batch)
        if y_true:
            y_true = np.concatenate(y_true)
            y_pred = np.concatenate(y_pred)
            # ensure target_names length matches number of classes used in predictions
            class_indices_present = np.unique(np.concatenate([y_true, y_pred]))
            # Create ordered list of present class names by index
            class_names_present = [idx_to_label[int(i)] for i in class_indices_present]
            print("Classification report (only classes present in predictions):")
            print(classification_report(y_true, y_pred, labels=class_indices_present, target_names=class_names_present))
            cm = confusion_matrix(y_true, y_pred, labels=class_indices_present)
            try:
                plot_confusion_matrix(cm, class_names_present, os.path.join(out_dir, "confusion_matrix.png"))
            except Exception as e:
                print("[WARN] plotting confusion matrix failed:", e)
        else:
            print("[WARN] No test labels found for evaluation (or test set empty).")
    else:
        print("Multilabel mode: skipping confusion matrix. Use AUC / per-class metrics for evaluation.")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--data_dir", default="./FieldPlant.v2-plantdoctor.tensorflow", help="Dataset root folder")
    p.add_argument("--img_size", type=int, default=224)
    p.add_argument("--batch_size", type=int, default=32)
    p.add_argument("--epochs", type=int, default=30)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--dropout", type=float, default=0.4)
    p.add_argument("--output_dir", default="./outputs")
    p.add_argument("--agg_method", choices=['largest', 'majority', 'first', 'multilabel'], default='largest')
    p.add_argument("--cache", action="store_true", help="Enable tf.data cache() for faster epoch times (if dataset fits in RAM)")
    p.add_argument("--mixed_precision", action="store_true", help="Enable mixed precision policy (mixed_float16). Test stability)")
    p.add_argument("--patience", type=int, default=6)
    args = p.parse_args()
    main(args)