#!/usr/bin/env python3
# =========================================================
# Model    4: Depression Screening Tool
# Domain : Health & Medicine
# File   : depression_screening_tool.onnx
# Output : depression_score
# =========================================================
# Screens for depressive symptom burden using validated PHQ-adjacent behavioural signals.
#
# Input features (shape [1, 5]):
#   [0] anhedonia                      — Loss of interest / pleasure score 0–1
#   [1] sleep_disturbance              — Sleep quality issues 0–1
#   [2] fatigue                        — Persistent fatigue 0–1
#   [3] concentration_loss             — Difficulty concentrating 0–1
#   [4] social_withdrawal              — Social withdrawal 0–1
#
# Score < 0.5 → LOW BURDEN ✅
# Score ≥ 0.5 → HIGH BURDEN 🔵
#
# Run : py run_depression_screening_tool.py
# Need: pip install onnxruntime numpy
# =========================================================

import numpy as np
import onnxruntime as rt
import os

MODEL_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "depression_screening_tool.onnx")

print(f"\nLoading depression_screening_tool.onnx ...")
session = rt.InferenceSession(MODEL_PATH)
print("Model ready!\n")

def predict(values: list) -> dict:
    """Run inference. Pass a list of 5 floats."""
    x = np.array([values], dtype=np.float32)
    score = float(session.run(None, {"features": x})[0][0][0])
    label = "HIGH BURDEN 🔵" if score >= 0.5 else "LOW BURDEN ✅"
    conf  = score if score >= 0.5 else 1 - score
    bar   = "█" * int(conf * 20) + "░" * (20 - int(conf * 20))
    return {"score": score, "label": label, "confidence": conf, "bar": bar}

def show(result, values, label=""):
    if label: print(f"  Scenario   : {label}")
    print(f"  Input      : {values}")
    print(f"  Result     : {result['label']}")
    print(f"  Confidence : [{result['bar']}] {result['confidence']*100:.1f}%")
    print(f"  Raw score  : {result['score']:.4f}")
    print()

# ── Demo ──────────────────────────────────────────────────
print("=" * 58)
print(f"  Depression Screening Tool — Demo")
print("=" * 58 + "\n")

samples = [
    {"label": "Mild symptoms", "values": [0.1, 0.2, 0.2, 0.1, 0.1], "expected": "LOW BURDEN"},
    {"label": "Severe depression signs", "values": [0.9, 0.8, 0.9, 0.8, 0.9], "expected": "HIGH BURDEN"},
    {"label": "Moderate", "values": [0.5, 0.6, 0.5, 0.5, 0.6], "expected": "HIGH BURDEN"},
]
for s in samples:
    show(predict(s["values"]), s["values"], s["label"])

# ── Interactive ───────────────────────────────────────────
print("✏️  Type 5 comma-separated values (or 'quit'):")
print(f"   Features: anhedonia, sleep_disturbance, fatigue, concentration_loss, social_withdrawal\n")
while True:
    raw = input("   > ").strip()
    if raw.lower() in ("quit","exit","q"): break
    if not raw: continue
    try:
        vals = [float(x) for x in raw.split(",")]
        if len(vals) != 5: print(f"   Need exactly 5 values\n"); continue
        show(predict(vals), vals)
    except ValueError:
        print("   Numbers only, please\n")
