from flask import Flask, render_template, request, jsonify
from PIL import Image, ImageOps
import numpy as np
import cv2
import tensorflow as tf

app = Flask(__name__)

model = tf.keras.models.load_model("model/xray_model.hdf5")
class_names = ["NORMAL", "PNEUMONIA"]

def prepare_image(image):
    size = (180, 180)
    image = ImageOps.fit(image, size, Image.Resampling.LANCZOS)
    image = np.asarray(image)
    img = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    img = img[np.newaxis, ...]
    return img

@app.route("/", methods=["GET"])
def index():
    return render_template("index.html")

@app.route("/predict", methods=["POST"])
def predict():
    file = request.files["image"]
    img = Image.open(file.stream)
    processed = prepare_image(img)
    predictions = model.predict(processed)
    score = tf.nn.softmax(predictions[0])

    result = class_names[np.argmax(score)]
    confidence = float(np.max(score) * 100)

    return jsonify({
        "class": result,
        "confidence": round(confidence, 2)
    })

if __name__ == "__main__":
    app.run(debug=True)
