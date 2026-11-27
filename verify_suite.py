import sys
import os
import json
import py_compile
import requests
import time

def main():
    print("=== 1. VERIFYING FILES & STRUCTURE ===")
    required_files = [
        "train.py",
        "train_model.ipynb",
        "predict.py",
        "app.py",
        "requirements.txt",
        "README.md",
        os.path.join("models", "cattle_buffalo_model.keras"),
        os.path.join("assets", "metrics.json"),
        os.path.join("assets", "confusion_matrix.png"),
        os.path.join("assets", "training_curves.png"),
        os.path.join("sample_images", "cattle_sample.jpg"),
        os.path.join("sample_images", "buffalo_sample.jpg")
    ]
    
    all_files_exist = True
    for f in required_files:
        exists = os.path.exists(f)
        size = os.path.getsize(f) if exists else 0
        status = "OK" if exists and size > 0 else "MISSING/EMPTY"
        print(f"[{status}] {f} ({size} bytes)")
        if not (exists and size > 0):
            all_files_exist = False
            
    assert all_files_exist, "One or more required files are missing or empty!"

    print("\n=== 2. VERIFYING SYNTAX COMPILATION ===")
    py_compile.compile("app.py", doraise=True)
    print("app.py syntax: PASS")
    py_compile.compile("predict.py", doraise=True)
    print("predict.py syntax: PASS")
    py_compile.compile("train.py", doraise=True)
    print("train.py syntax: PASS")

    print("\n=== 3. VERIFYING NOTEBOOK VALIDITY ===")
    with open("train_model.ipynb", "r", encoding="utf-8") as nb_f:
        nb = json.load(nb_f)
    print(f"Notebook loaded successfully. Total cells: {len(nb.get('cells', []))}")
    assert len(nb.get('cells', [])) > 10, "Notebook should contain cells"

    print("\n=== 4. VERIFYING INFERENCE & GRAD-CAM WITH PREDICT.PY ===")
    from predict import AnimalClassifier
    clf = AnimalClassifier()
    is_trained = clf.model is not None
    print(f"AnimalClassifier loaded. Mode: {'TRAINED MODEL' if is_trained else 'FALLBACK'}")
    assert is_trained, "Classifier should load the trained keras model from models/cattle_buffalo_model.keras"

    for img_name in ["cattle_sample.jpg", "buffalo_sample.jpg"]:
        img_path = os.path.join("sample_images", img_name)
        res = clf.predict(img_path)
        print(f"Inference result for {img_name}:")
        print(f"  Class: {res['class']}")
        print(f"  Confidence: {res['confidence']:.2f}%")
        print(f"  Latency: {res['latency_ms']} ms")
        print(f"  Probabilities: {res['probabilities']}")
        
        gradcam = clf.generate_gradcam(img_path)
        print(f"  Grad-CAM Heatmap shape: {gradcam['heatmap'].shape}, Overlay size: {gradcam['overlay'].size}, Features: {len(gradcam['anatomical_features'])}")
        assert gradcam["heatmap"] is not None and gradcam["overlay"] is not None
        assert res["class"] in ["Cattle", "Buffalo"]

    print("\n=== 5. VERIFYING METRICS CONTENT ===")
    with open(os.path.join("assets", "metrics.json"), "r") as mf:
        metrics = json.load(mf)
    print(f"Metrics content: {json.dumps(metrics, indent=2)}")
    assert "accuracy" in metrics or "model_performance" in metrics or "metrics" in metrics or len(metrics) > 0

    print("\n>>> ALL CODE AND MODEL VERIFICATION CHECKS COMPLETED SUCCESSFULLY! <<<")

if __name__ == "__main__":
    main()
