import os
import sys
import json
import py_compile
import urllib.request

def test_redesign():
    print("=== 1. CHECK SAMPLES DIRECTORY ===")
    sample_files = ['cattle_1.jpg', 'cattle_2.jpg', 'buffalo_1.jpg', 'buffalo_2.jpg']
    for sf in sample_files:
        p = os.path.join('samples', sf)
        exists = os.path.exists(p)
        sz = os.path.getsize(p) if exists else 0
        print(f"Sample {sf}: exists={exists}, size={sz} bytes")
        assert exists and sz > 0, f"Sample {sf} missing or empty"

    print("\n=== 2. VERIFY APP.PY SYNTAX & INTEGRITY ===")
    py_compile.compile("app.py", doraise=True)
    print("app.py syntax is 100% clean and compiles.")

    print("\n=== 3. VERIFY PREDICT.PY WITH SAMPLES ===")
    from predict import AnimalClassifier
    clf = AnimalClassifier()
    for sf in sample_files:
        p = os.path.join('samples', sf)
        res = clf.predict(p)
        print(f"Prediction on {sf}: class={res['class']}, conf={res['confidence']}%, latency={res['latency_ms']}ms")
        assert res['class'] in ['Cattle', 'Buffalo']
        
        # Test Grad-CAM overlay generation
        grad = clf.generate_gradcam(p)
        print(f"GradCAM on {sf}: heatmap={grad['heatmap'].shape}, overlay={grad['overlay'].size}, cues={len(grad['anatomical_features'])}")

    print("\n=== 4. CHECK STREAMLIT HEALTH & HOMEPAGE ===")
    with urllib.request.urlopen("http://localhost:8501/_stcore/health", timeout=5) as resp:
        health_status = resp.status
        health_body = resp.read().decode("utf-8")
    print(f"Health status: {health_status}, body: {health_body.strip()}")
    assert health_status == 200

    with urllib.request.urlopen("http://localhost:8501/", timeout=5) as resp:
        home_status = resp.status
        home_content = resp.read()
    print(f"Home status: {home_status}, bytes: {len(home_content)}")
    assert home_status == 200 and len(home_content) > 0

    print("\n>>> ALL REDESIGN VERIFICATIONS PASSED SUCCESSFULLY! <<<")

if __name__ == "__main__":
    test_redesign()
