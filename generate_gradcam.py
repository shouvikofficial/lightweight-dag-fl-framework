"""
================================================================================
 EXPLAINABLE AI (XAI): GRAD-CAM CLINICAL INTERPRETABILITY MODULE
================================================================================
Generates Gradient-Weighted Class Activation Maps (Grad-CAM) to visualize the
regions of skin lesions that the trained global DenseNet201 model focuses on
when making diagnostic classifications.

Visual Pipeline (Figure 7):
  Col 1: Raw Original Dermoscopic Image (ISIC 2019)
  Col 2: DullRazor + Shades-of-Gray Preprocessed Image (Hair removed)
  Col 3: Grad-CAM Activation Heatmap (Jet Colormap)
  Col 4: Heatmap Overlay with Prediction, Ground Truth, and Confidence

Usage:
  python generate_gradcam.py
================================================================================
"""

import os
import sys
import cv2
import pandas as pd
import numpy as np
import tensorflow as tf
import matplotlib.pyplot as plt

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"

from models.model import build_model, get_preprocess_input
from preprocessing.dataset_loader import (
    remove_hair_cv,
    shades_of_gray_cv,
    load_and_preprocess_metadata,
    CLASS_NAMES,
    IMAGE_SIZE,
)

OUTPUT_DIR    = "models/plots"
PARTITION_DIR = "dataset/partitions"
IMAGE_ROOT    = "dataset/raw/ISIC_2019_Training_Input"
WEIGHTS_PATH  = "models/fl_checkpoints/fl_global_latest.weights.h5"

os.makedirs(OUTPUT_DIR, exist_ok=True)

plt.style.use('seaborn-v0_8-whitegrid' if 'seaborn-v0_8-whitegrid' in plt.style.available else 'default')
plt.rcParams['font.family']     = 'sans-serif'
plt.rcParams['font.sans-serif'] = ['DejaVu Sans', 'Arial', 'Helvetica']


def find_last_conv_layer(backbone):
    """Locates the final convolutional/activation layer of DenseNet201."""
    for layer in reversed(backbone.layers):
        if isinstance(layer, tf.keras.layers.Conv2D) or "concat" in layer.name or "relu" in layer.name:
            return layer.name
    return backbone.layers[-1].name


def compute_gradcam(model, img_tensor, meta_tensor, class_idx=None):
    """
    Computes Grad-CAM heatmap for a given input image and metadata vector.
    """
    backbone = model.get_layer("densenet201")
    last_conv_layer_name = find_last_conv_layer(backbone)

    # Sub-model mapping image input -> last conv layer activations
    grad_model = tf.keras.models.Model(
        inputs=backbone.input,
        outputs=[backbone.get_layer(last_conv_layer_name).output, backbone.output]
    )

    with tf.GradientTape() as tape:
        # 1. Forward through backbone to get feature maps
        conv_outputs, backbone_out = grad_model(img_tensor)
        tape.watch(conv_outputs)

        # 2. Re-route through the rest of the model architecture
        # Dual feature pooling
        gap = tf.keras.layers.GlobalAveragePooling2D()(conv_outputs)
        gem = tf.keras.layers.GlobalMaxPooling2D()(conv_outputs)
        pooled = tf.keras.layers.Concatenate()([gap, gem])

        # Dense head layers
        vis_features = model.get_layer("visual_dense")(
            model.get_layer("visual_dropout")(
                model.get_layer("visual_bn")(pooled)
            )
        )
        meta_dense1 = model.get_layer("meta_dense1")(meta_tensor)
        meta_bn1    = model.get_layer("meta_bn1")(meta_dense1)
        meta_dense2 = model.get_layer("meta_dense2")(meta_bn1)
        meta_bn2    = model.get_layer("meta_bn2")(meta_dense2)

        fused = model.get_layer("fusion")([vis_features, meta_bn2])
        fused_dense = model.get_layer("fusion_dense")(fused)
        fused_bn = model.get_layer("fusion_bn")(fused_dense)
        fused_drop = model.get_layer("fusion_dropout")(fused_bn)
        preds = model.get_layer("predictions")(fused_drop)

        if class_idx is None:
            class_idx = tf.argmax(preds[0])
        loss = preds[:, class_idx]

    # Compute gradients of top predicted class w.r.t. conv feature maps
    grads = tape.gradient(loss, conv_outputs)
    pooled_grads = tf.reduce_mean(grads, axis=(0, 1, 2))

    # Weight the channels by gradient importance
    conv_outputs = conv_outputs[0]
    heatmap = conv_outputs @ pooled_grads[..., tf.newaxis]
    heatmap = tf.squeeze(heatmap)

    # ReLU on heatmap to keep only positive contributions to class
    heatmap = tf.maximum(heatmap, 0.0) / (tf.math.reduce_max(heatmap) + 1e-8)
    return heatmap.numpy(), preds.numpy()[0]


def generate_gradcam_figure():
    print("=" * 80)
    print(" 🔬 GENERATING FIGURE 7: EXPLAINABLE AI (GRAD-CAM CLINICAL HEATMAPS)")
    print("=" * 80)

    # 1. Load Trained Global Model
    if not os.path.exists(WEIGHTS_PATH):
        weights_alt = "models/fl_checkpoints/fl_global_round_20.weights.h5"
        w_path = weights_alt if os.path.exists(weights_alt) else None
    else:
        w_path = WEIGHTS_PATH

    print(f"📦 Building DenseNet201 Multimodal Architecture...")
    model = build_model("densenet201", num_classes=5)
    if w_path:
        model.load_weights(w_path)
        print(f"   ✅ Successfully loaded checkpoint: {w_path}")
    else:
        print("   ⚠️ No trained checkpoint found. Using initialized weights.")

    # 2. Select 1 Representative Sample per Class
    test_csv = os.path.join(PARTITION_DIR, "global_test.csv")
    df_test  = pd.read_csv(test_csv)
    meta_lookup = load_and_preprocess_metadata()
    base_preprocess = get_preprocess_input("densenet201")

    selected_samples = []
    for cls_name in CLASS_NAMES:
        cls_df = df_test[df_test["label"] == cls_name]
        if not cls_df.empty:
            sample_row = cls_df.iloc[0]
            selected_samples.append({
                "image_name": sample_row["image"],
                "true_label": cls_name,
            })

    print(f"🖼️ Extracted {len(selected_samples)} test samples (one per diagnostic category).")

    # 3. Setup High-Resolution Grid Plot
    num_samples = len(selected_samples)
    fig, axs = plt.subplots(num_samples, 4, figsize=(16, 3.8 * num_samples), dpi=300)

    col_headers = [
        "1. Raw Dermoscopic Image",
        "2. DullRazor Preprocessed",
        "3. Grad-CAM Saliency Map",
        "4. Diagnostic Overlay"
    ]

    for row_idx, sample_info in enumerate(selected_samples):
        img_name = sample_info["image_name"]
        true_lbl = sample_info["true_label"]

        # Ensure correct image filename extension
        if not img_name.lower().endswith(".jpg"):
            img_file = f"{img_name}.jpg"
        else:
            img_file = img_name

        img_path = os.path.join(IMAGE_ROOT, img_file)
        if not os.path.exists(img_path):
            img_path = os.path.join(IMAGE_ROOT, img_name.replace(".jpg", "") + ".jpg")

        # Load Raw Image
        raw_bgr = cv2.imread(img_path)
        if raw_bgr is None:
            raw_rgb = np.zeros((IMAGE_SIZE, IMAGE_SIZE, 3), dtype=np.uint8)
        else:
            raw_rgb = cv2.cvtColor(raw_bgr, cv2.COLOR_BGR2RGB)
            raw_rgb = cv2.resize(raw_rgb, (IMAGE_SIZE, IMAGE_SIZE))

        # Preprocessing: DullRazor (hair removal) + Shades-of-Gray
        prep_img = remove_hair_cv(raw_rgb)
        prep_img = shades_of_gray_cv(prep_img)
        prep_display = np.clip(prep_img, 0, 255).astype(np.uint8)

        # Multimodal Preprocessing for Model Inference
        model_img_input = base_preprocess(prep_img.copy())
        model_img_batch = np.expand_dims(model_img_input, axis=0)

        img_id_clean = os.path.splitext(os.path.basename(img_file))[0]
        meta_vec = meta_lookup.get(img_id_clean, np.array([0.0, 1.0, 0.0], dtype=np.float32))
        meta_batch = np.expand_dims(meta_vec, axis=0)

        # Compute Grad-CAM
        heatmap, pred_probs = compute_gradcam(model, model_img_batch, meta_batch)
        pred_cls_idx = int(np.argmax(pred_probs))
        pred_cls_name = CLASS_NAMES[pred_cls_idx]
        confidence = pred_probs[pred_cls_idx] * 100.0

        # Resize heatmap and apply colormap
        heatmap_resized = cv2.resize(heatmap, (IMAGE_SIZE, IMAGE_SIZE))
        heatmap_uint8 = np.uint8(255 * heatmap_resized)
        heatmap_colored = cv2.applyColorMap(heatmap_uint8, cv2.COLORMAP_JET)
        heatmap_colored_rgb = cv2.cvtColor(heatmap_colored, cv2.COLOR_BGR2RGB)

        # Overlay Heatmap on Preprocessed Image (0.6 image + 0.4 heatmap)
        overlay = cv2.addWeighted(prep_display, 0.6, heatmap_colored_rgb, 0.4, 0)

        # ── Plotting 4 Columns ──
        # Col 1: Raw
        axs[row_idx, 0].imshow(raw_rgb)
        axs[row_idx, 0].set_ylabel(f"Class: {true_lbl}\n({img_id_clean})", fontsize=11, fontweight='bold', labelpad=10)
        axs[row_idx, 0].axis('on')
        axs[row_idx, 0].set_xticks([])
        axs[row_idx, 0].set_yticks([])

        # Col 2: Preprocessed
        axs[row_idx, 1].imshow(prep_display)
        axs[row_idx, 1].axis('off')

        # Col 3: Heatmap
        axs[row_idx, 2].imshow(heatmap_resized, cmap='jet')
        axs[row_idx, 2].axis('off')

        # Col 4: Overlay + Diagnostic Details
        axs[row_idx, 3].imshow(overlay)
        status_color = "#28a745" if pred_cls_name == true_lbl else "#dc3545"
        axs[row_idx, 3].set_title(
            f"Pred: {pred_cls_name} ({confidence:.1f}%)\nTrue: {true_lbl}",
            fontsize=10, fontweight='bold', color=status_color, pad=6
        )
        axs[row_idx, 3].axis('off')

        # Add top column headers
        if row_idx == 0:
            for c_idx in range(4):
                axs[0, c_idx].set_title(col_headers[c_idx], fontsize=12, fontweight='bold', pad=12)

    plt.suptitle(
        "Figure 7: Explainable AI (Grad-CAM) Visual Saliency Across Diagnostic Categories\n"
        "Demonstrating Visual Attention Alignment with Pathological Pigment Networks on Skin Lesions",
        fontsize=13, fontweight='bold', y=0.995
    )
    plt.tight_layout()

    out_path = os.path.join(OUTPUT_DIR, "figure_7_gradcam_explainability.png")
    plt.savefig(out_path, dpi=300, bbox_inches='tight')
    plt.close()
    print(f"\n📊 Figure 7 Successfully Saved -> {out_path}")
    print("=" * 80)


if __name__ == "__main__":
    generate_gradcam_figure()
