import os, numpy as np, pytest
from PIL import Image
import app as A
def test_preprocess_shape_and_range():
    x = A.preprocess(Image.new("RGBA", (300, 150), (255, 0, 0, 128)))
    assert x.shape == (1, 224, 224, 3) and x.dtype == np.float32 and x.max() <= 255
@pytest.mark.skipif(not A.MODEL_PATH.exists(), reason="Trained model crack_cnn.keras not present")
def test_real_model_outputs_probability():
    A.load_model(); assert A._model is not None
    label, conf, raw = A.classify(Image.new("RGB", (224, 224), (128, 128, 128)))
    assert label in ("Crack", "No Crack") and 0 <= raw <= 1 and 50 <= conf <= 100
