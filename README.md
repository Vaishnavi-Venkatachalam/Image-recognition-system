# Image-recognition-system
Image classification model to identify objects in images.
import os
import numpy as np
import cv2
from flask import Flask, render_template_string, request
import tensorflow as tf
from tensorflow.keras import layers, models
from tensorflow.keras.datasets import cifar10
from tensorflow.keras.models import load_model

# -------------------- Step 1: Train and Save Model --------------------
MODEL_PATH = 'model.h5'
if not os.path.exists(MODEL_PATH):
    print("Training model...")

    (x_train, y_train), (x_test, y_test) = cifar10.load_data()
    x_train, x_test = x_train / 255.0, x_test / 255.0
    y_train = tf.keras.utils.to_categorical(y_train, 10)
    y_test = tf.keras.utils.to_categorical(y_test, 10)

    model = models.Sequential([
        layers.Conv2D(32, (3, 3), activation='relu', input_shape=(32, 32, 3)),
        layers.MaxPooling2D((2, 2)),
        layers.Conv2D(64, (3, 3), activation='relu'),
        layers.MaxPooling2D((2, 2)),
        layers.Flatten(),
        layers.Dense(64, activation='relu'),
        layers.Dense(10, activation='softmax')
    ])

    model.compile(optimizer='adam',
                  loss='categorical_crossentropy',
                  metrics=['accuracy'])

    model.fit(x_train, y_train, epochs=10, validation_data=(x_test, y_test))
    model.save(MODEL_PATH)
    print("Model trained and saved.")
else:
    print("Model already exists. Skipping training.")

# -------------------- Step 2: Flask Web App --------------------
app = Flask(__name__)
model = load_model(MODEL_PATH)
class_names = ['Airplane', 'Automobile', 'Bird', 'Cat', 'Deer',
               'Dog', 'Frog', 'Horse', 'Ship', 'Truck']

UPLOAD_FOLDER = 'static'
os.makedirs(UPLOAD_FOLDER, exist_ok=True)

def preprocess_image(image_path):
    img = cv2.imread(image_path)
    img = cv2.resize(img, (32, 32))
    img = img.astype('float32') / 255.0
    img = np.expand_dims(img, axis=0)
    return img

# -------------------- HTML Templates --------------------
INDEX_HTML = '''
<!DOCTYPE html>
<html>
<head><title>Image Recognition</title></head>
<body>
    <h2>Upload an Image</h2>
    <form action="/predict" method="post" enctype="multipart/form-data">
        <input type="file" name="image" required>
        <input type="submit" value="Predict">
    </form>
</body>
</html>
'''

RESULT_HTML = '''
<!DOCTYPE html>
<html>
<head><title>Prediction Result</title></head>
<body>
    <h2>Prediction: {{ label }}</h2>
    <p>Confidence: {{ confidence }}%</p>
    <img src="{{ image_path }}" width="200">
    <br><br>
    <a href="/">Try another image</a>
</body>
</html>
'''

@app.route('/')
def index():
    return render_template_string(INDEX_HTML)

@app.route('/predict', methods=['POST'])
def predict():
    file = request.files['image']
    filepath = os.path.join(UPLOAD_FOLDER, file.filename)
    file.save(filepath)

    img = preprocess_image(filepath)
    prediction = model.predict(img)
    class_id = np.argmax(prediction)
    confidence = round(float(np.max(prediction)) * 100, 2)
    label = class_names[class_id]

    return render_template_string(RESULT_HTML, label=label, confidence=confidence, image_path=filepath)

if __name__ == '__main__':
    app.run(debug=True)

