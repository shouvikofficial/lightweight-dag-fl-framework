import os
import tensorflow as tf
import numpy as np

from run_server import _evaluate_global_test
from models.model import build_model

WEIGHTS_PATH = "models/fl_checkpoints/fl_global_round_20_image_only.weights.h5"

if __name__ == "__main__":
    print(f"Loading final weights from: {WEIGHTS_PATH}")
    model = build_model("densenet201", num_classes=5, enable_multimodal=False)
    model.load_weights(WEIGHTS_PATH)
    weights = model.get_weights()

    print("Evaluating final round 20 weights on global test set...")
    metrics = _evaluate_global_test(weights, model_name="densenet201", use_tta=False, enable_multimodal=False)
    
    print("\n" + "="*50)
    print("   FINAL ROUND 20 IMAGE-ONLY EVALUATION RESULTS")
    print("="*50)
    print(f"  Loss                 : {metrics['loss']:.4f}")
    print(f"  Accuracy             : {metrics['accuracy']*100:.2f}% ({metrics['accuracy']:.4f})")
    print(f"  Precision (Macro)    : {metrics['precision']:.4f}")
    print(f"  Recall (Sensitivity) : {metrics['recall']:.4f}")
    print(f"  F1-Score (Macro)     : {metrics['f1_macro']:.4f}")
    print(f"  ROC-AUC (Macro OVR)  : {metrics['roc_auc_ovr']:.4f}")
    print("="*50 + "\n")
