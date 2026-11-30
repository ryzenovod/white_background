import glob
import numpy as np
import tensorflow as tf
import onnxruntime as ort
from PIL import Image

model = tf.lite.Interpreter(model_path="public/vision/selfie_multiclass_256x256.tflite", num_threads=1)
model.allocate_tensors()
inp, out = model.get_input_details()[0], model.get_output_details()[0]
assert tuple(inp["shape"]) == (1,256,256,3), inp
assert tuple(out["shape"]) == (1,256,256,6), out
session = ort.InferenceSession("public/vision/person.onnx", providers=["CPUExecutionProvider"])
images = sorted(glob.glob("src/assets/images/demo_*.jpg"))
assert len(images)>=3
for path in images:
    x = np.asarray(Image.open(path).convert("RGB").resize((256,256)), dtype=np.float32)[None]/127.5-1
    model.set_tensor(inp["index"], x)
    model.invoke()
    a = model.get_tensor(out["index"])
    b = session.run(None,{session.get_inputs()[0].name:x})[0]
    assert a.shape == b.shape
    np.testing.assert_allclose(a,b,atol=0.015,rtol=0.005)
    agreement = np.mean(np.argmax(a,axis=-1)==np.argmax(b,axis=-1))
    print("PERSON_MODEL_PARITY",path,float(agreement))
    assert agreement > 0.995
