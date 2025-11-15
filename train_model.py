#!/usr/bin/env python3
"""
train_model_csv.py

Train using Roboflow TF-style export (images in split folders, CSV labels).

Main features:
- Reads annotation CSVs in train/valid/test splits (auto-detects filename and label columns).
- Builds tf.data pipelines from file paths + labels.
- Uses augmentation, trains a Keras CNN, runs on macOS MPS when tensorflow-macos + tensorflow-metal are installed.
- Saves best model and plots.

Usage:
python train_model_csv.py --data_dir ./FieldPlant.v2-plantdoctor.tensorflow --epochs 25 --batch_size 32
"""
import os
import glob
import argparse
import datetime
import itertools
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

FNAME_CANDIDATES = ['image', 'image_name', 'image_filename', 'filename', 'file', 'file_name', 'name']
LABEL_CANDIDATES = ['label', 'class', 'class_name', 'category', 'labels', 'annotation']

def check_devices():
    print("TensorFlow version:", tf.__version__)
    print("Physical devices:", tf.config.list_physical_devices())
    gpus = tf.config.list_physical_devices('GPU')
    print("GPUs:", gpus)

def find_annotation_csv(split_dir):
    candidates = glob.glob(os.path.join(split_dir, "*annotations*.csv")) + \
                 glob.glob(os.path.join(split_dir, "*_annotations.csv")) + \
                 glob.glob(os.path.join(split_dir, "*labels*.csv")) + \
                 glob.glob(os.path.join(split_dir, "*.csv"))
    if not candidates:
        return None
    for c in candidates:
        if os.path.basename(c).startswith("_"):
            return c
    return candidates[0]

def read_annotations(split_dir):
    ann = find_annotation_csv(split_dir)
    if not ann:
        return None
    if HAS_PANDAS:
        df = pd.read_csv(ann)
        cols = list(df.columns)
        fname_col = next((c for c in cols if c.lower() in FNAME_CANDIDATES), None)
        label_col = next((c for c in cols if c.lower() in LABEL_CANDIDATES), None)
        if fname_col is None or label_col is None:
            # fallback: try first two columns
            fname_col = cols[0] if cols else None
            label_col = cols[1] if len(cols) > 1 else None
        # Return series
        return df[[fname_col, label_col]].rename(columns={fname_col: 'filename', label_col: 'label'})
    else:
        # Use csv module fallback
        import csv
        rows = []
        with open(ann, newline='', encoding='utf-8') as fh:
            reader = csv.reader(fh)
            header = next(reader, None)
            if header is None:
                return None
            fname_col = next((c for c in header if c.lower() in FNAME_CANDIDATES), None)
            label_col = next((c for c in header if c.lower() in LABEL_CANDIDATES), None)
            if fname_col is None or label_col is None:
                fname_col = header[0] if header else None
                label_col = header[1] if len(header) > 1 else None
            fname_idx = header.index(fname_col) if fname_col in header else 0
            label_idx = header.index(label_col) if label_col in header else 1
            for r in reader:
                if len(r) > max(fname_idx, label_idx):
                    rows.append((r[fname_idx], r[label_idx]))
        import pandas as pd
        return pd.DataFrame(rows, columns=['filename','label'])

def build_file_label_lists(data_dir, split):
    split_dir = os.path.join(data_dir, split)
    df = read_annotations(split_dir)
    if df is None or df.empty:
        # attempt to infer labels from folder structure (if any)
        print(f"[WARN] No CSV annotations for split {split}. Trying subfolders.")
        classes = []
        filepaths = []
        labels = []
        if os.path.isdir(split_dir):
            for cls in sorted(os.listdir(split_dir)):
                cls_dir = os.path.join(split_dir, cls)
                if os.path.isdir(cls_dir):
                    img_files = [f for f in os.listdir(cls_dir) if os.path.isfile(os.path.join(cls_dir, f))]
                    for f in img_files:
                        filepaths.append(os.path.join(cls_dir, f))
                        labels.append(cls)
                    classes.append(cls)
        return filepaths, labels
    # Now df has 'filename' and 'label' columns
    filenames = df['filename'].astype(str).tolist()
    labels = df['label'].astype(str).tolist()
    filepaths = []
    for fn in filenames:
        # If filename already looks like a full path, try it; otherwise join with split_dir
        fn = fn.strip()
        p1 = os.path.join(split_dir, fn)
        p2 = fn
        if os.path.isfile(p1):
            filepaths.append(p1)
        elif os.path.isfile(os.path.join(split_dir, os.path.basename(fn))):
            filepaths.append(os.path.join(split_dir, os.path.basename(fn)))
        elif os.path.isfile(p2):
            filepaths.append(p2)
        else:
            # try find by glob: maybe absolute filename changed, match by basename
            basename = os.path.basename(fn)
            found = glob.glob(os.path.join(split_dir, "**", basename), recursive=True)
            if found:
                filepaths.append(found[0])
            else:
                # As last resort, store p1 (it may still work on remote)
                filepaths.append(p1)
    return filepaths, labels

def prepare_datasets(data_dir, img_size=224, batch_size=32):
    train_files, train_labels = build_file_label_lists(data_dir, "train")
    val_files, val_labels = build_file_label_lists(data_dir, "valid")
    test_files, test_labels = build_file_label_lists(data_dir, "test")

    # Build label mapping from all labels present
    all_labels = list(dict.fromkeys(train_labels + val_labels + test_labels))  # keep order
    label_to_idx = {lab: i for i, lab in enumerate(sorted(set(all_labels)))}
    idx_to_label = {i: l for l, i in label_to_idx.items()}

    print("Detected classes:", label_to_idx)

    # Convert labels to indices
    y_train = [label_to_idx.get(l, -1) for l in train_labels]
    y_val = [label_to_idx.get(l, -1) for l in val_labels]
    y_test = [label_to_idx.get(l, -1) for l in test_labels]

    def dataset_from_lists(file_list, label_list, shuffle=False):
        files = tf.constant(file_list)
        labels = tf.constant(label_list, dtype=tf.int32)
        ds = tf.data.Dataset.from_tensor_slices((files, labels))
        if shuffle:
            ds = ds.shuffle(buffer_size=len(file_list) if len(file_list)>0 else 1024)
        def _load_image(path, label):
            img = tf.io.read_file(path)
            img = tf.image.decode_image(img, channels=3, expand_animations=False)
            img = tf.image.convert_image_dtype(img, tf.float32)  # 0-1
            img = tf.image.resize(img, [img_size, img_size])
            return img, label
        ds = ds.map(_load_image, num_parallel_calls=AUTOTUNE)
        ds = ds.batch(batch_size).prefetch(AUTOTUNE)
        return ds

    train_ds = dataset_from_lists(train_files, y_train, shuffle=True)
    val_ds = dataset_from_lists(val_files, y_val, shuffle=False)
    test_ds = dataset_from_lists(test_files, y_test, shuffle=False)

    return train_ds, val_ds, test_ds, idx_to_label

def get_augmentation_layer(img_size=(224,224)):
    return tf.keras.Sequential([
        tf.keras.layers.RandomFlip("horizontal"),
        tf.keras.layers.RandomRotation(0.08),
        tf.keras.layers.RandomZoom(0.08),
        tf.keras.layers.RandomContrast(0.06),
    ], name="data_augmentation")

def build_model(input_shape=(224,224,3), num_classes=2, dropout_rate=0.3):
    inputs = tf.keras.Input(shape=input_shape)
    x = get_augmentation_layer(input_shape[:2])(inputs)
    x = tf.keras.layers.Rescaling(1./1.0)(x)  # images already in 0-1 range
    # Simple conv stack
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
    outputs = tf.keras.layers.Dense(num_classes, activation='softmax')(x)
    model = tf.keras.Model(inputs, outputs, name="plant_disease_cnn")
    return model

def plot_history(history, out_dir):
    fig, axes = plt.subplots(1,2, figsize=(12,4))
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
    out_path = os.path.join(out_dir, "training_plots.png")
    plt.savefig(out_path)
    print("Saved training plots to", out_path)
    plt.close(fig)

def plot_confusion_matrix(cm, class_names, out_path):
    import numpy as np
    plt.figure(figsize=(8,6))
    plt.imshow(cm, interpolation='nearest', cmap=plt.cm.Blues)
    plt.title('Confusion matrix')
    plt.colorbar()
    tick_marks = np.arange(len(class_names))
    plt.xticks(tick_marks, class_names, rotation=45)
    plt.yticks(tick_marks, class_names)
    thresh = cm.max() / 2.
    for i, j in itertools.product(range(cm.shape[0]), range(cm.shape[1])):
        plt.text(j, i, format(cm[i, j], 'd'),
                 horizontalalignment="center",
                 color="white" if cm[i, j] > thresh else "black")
    plt.ylabel('True label')
    plt.xlabel('Predicted label')
    plt.tight_layout()
    plt.savefig(out_path)
    print("Saved confusion matrix to", out_path)
    plt.close()

def main(args):
    check_devices()

    train_ds, val_ds, test_ds, idx_to_label = prepare_datasets(
        args.data_dir,
        img_size=args.img_size,
        batch_size=args.batch_size
    )
    num_classes = len(idx_to_label)
    if num_classes == 0:
        raise SystemExit("No classes detected. Inspect CSVs with dataset_inspect_csv.py")

    model = build_model(input_shape=(args.img_size, args.img_size, 3),
                        num_classes=num_classes,
                        dropout_rate=args.dropout)

    model.compile(optimizer=tf.keras.optimizers.Adam(learning_rate=args.lr),
                  loss=tf.keras.losses.SparseCategoricalCrossentropy(),
                  metrics=['accuracy'])
    model.summary()

    timestamp = datetime.datetime.now().strftime("%Y%m%d-%H%M%S")
    out_dir = os.path.join(args.output_dir, timestamp)
    os.makedirs(out_dir, exist_ok=True)

    callbacks = [
        tf.keras.callbacks.ModelCheckpoint(
            filepath=os.path.join(out_dir, "best_model.h5"),
            monitor='val_accuracy',
            save_best_only=True,
            mode='max'
        ),
        tf.keras.callbacks.EarlyStopping(monitor='val_accuracy', patience=6, restore_best_weights=True),
        tf.keras.callbacks.ReduceLROnPlateau(monitor='val_loss', factor=0.5, patience=3, min_lr=1e-6)
    ]

    history = model.fit(train_ds, validation_data=val_ds, epochs=args.epochs, callbacks=callbacks)

    # Save model
    model_save_path = os.path.join(out_dir, "saved_model")
    model.save(model_save_path)
    print("Saved model to", model_save_path)

    plot_history(history, out_dir)

    # Evaluate on test set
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
        class_names = [idx_to_label[i] for i in sorted(idx_to_label.keys())]
        print("Classification report:")
        print(classification_report(y_true, y_pred, target_names=class_names))
        cm = confusion_matrix(y_true, y_pred)
        plot_confusion_matrix(cm, class_names, os.path.join(out_dir, "confusion_matrix.png"))
    else:
        print("Test set empty or unreadable; no evaluation performed.")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--data_dir", type=str, default="./FieldPlant.v2-plantdoctor.tensorflow")
    parser.add_argument("--img_size", type=int, default=224)
    parser.add_argument("--batch_size", type=int, default=32)
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--dropout", type=float, default=0.4)
    parser.add_argument("--output_dir", type=str, default="./outputs")
    args = parser.parse_args()
    main(args)