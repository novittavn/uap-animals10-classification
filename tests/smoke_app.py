"""Optional integration smoke test after installing project requirements."""
from pathlib import Path
import sys
import numpy as np
from streamlit.testing.v1 import AppTest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

def main():
    at = AppTest.from_file(str(ROOT / "app.py"), default_timeout=120).run()
    for page in ("home", "evaluation", "dataset"):
        at.query_params["page"] = page
        at.run()
        assert not at.exception, (page, at.exception)
        assert not at.error, (page, at.error)
        print("OK page:", page)
    for order in ["Foto tersedikit", "Nama hewan"]:
        at.selectbox(key="photo_rank").set_value(order).run()
        assert not at.exception and not at.error
    print("OK dataset ordering")
    at.query_params["page"] = "evaluation"
    at.run()
    at.selectbox(key="focus_model").set_value("CNN")
    at.radio(key="curve_kind").set_value("Loss")
    at.radio(key="units").set_value("Persentase per baris")
    at.selectbox(key="rank").set_value("F1 tertinggi").run()
    assert not at.exception and not at.error
    print("OK CNN, loss, normalized matrix and F1 ordering")
    at.selectbox(key="focus_model").set_value("MobileNetV2").run()
    assert not at.exception, at.exception
    assert not at.error, at.error
    print("OK MobileNetV2 evaluation")
    # Synthetic pixels only check the inference and Grad-CAM pipelines,
    # not prediction correctness on any particular animal.
    from app import ART, load_model, predict, grad_cam
    arr = np.random.default_rng(42).uniform(0, 255, (1, 224, 224, 3)).astype(np.float32)
    for key in ("cnn", "mobilenetv2"):
        model = load_model(key, (ART / f"{key}.keras").stat().st_mtime_ns)
        prob = predict(model, arr)
        assert prob.shape == (10,) and np.isfinite(prob).all()
        assert abs(float(prob.sum()) - 1) < 1e-4
        overlay = grad_cam(model, arr, int(prob.argmax()))
        assert overlay.size == (224, 224)
        print("OK checkpoint, inference and Grad-CAM:", key)

if __name__ == "__main__":
    main()
