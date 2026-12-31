from flask import Flask, render_template, request
import tensorflow as tf
import numpy as np
from PIL import Image
import os
os.environ['TF_ENABLE_ONEDNN_OPTS'] = '0'

# Initialize app
app = Flask(__name__)

# Load trained model
model = tf.keras.models.load_model("model.h5")

# Class labels (IMPORTANT: same order as training folders)
classes = ['Anthracnose', 'Bacterial Canker', 'Cutting Weevil',
           'Die Back', 'Gall Midge', 'Healthy',
           'Powdery Mildew', 'Sooty Mould']

# Upload folder — must be inside static/ so Flask can serve it via URL
UPLOAD_FOLDER = os.path.join("static", "uploads")
os.makedirs(UPLOAD_FOLDER, exist_ok=True)   # FIX 1: auto-create folder if missing
app.config['UPLOAD_FOLDER'] = UPLOAD_FOLDER

# Allowed file extensions
ALLOWED_EXTENSIONS = {'png', 'jpg', 'jpeg', 'gif', 'webp'}

def allowed_file(filename):
    return '.' in filename and filename.rsplit('.', 1)[1].lower() in ALLOWED_EXTENSIONS

# Home route
@app.route('/')
def index():
    return render_template('index.html')

# Prediction route
@app.route('/predict', methods=['POST'])
def predict():
    if 'file' not in request.files:
        return render_template('index.html', error="No file part in request.")

    file = request.files['file']

    if file.filename == '':
        return render_template('index.html', error="No file selected.")

    # FIX 2: validate file extension before saving
    if not allowed_file(file.filename):
        return render_template('index.html', error="Invalid file type. Please upload an image (png, jpg, jpeg).")

    try:
        # Save file
        filename = file.filename
        filepath = os.path.join(app.config['UPLOAD_FOLDER'], filename)
        file.save(filepath)

        # Preprocess image
        img = Image.open(filepath).convert('RGB')   # convert ensures no alpha channel issues
        img = img.resize((224, 224))
        img_array = np.array(img) / 255.0
        img_array = np.expand_dims(img_array, axis=0)

        # Prediction
        prediction = model.predict(img_array)
        predicted_class = classes[np.argmax(prediction)]
        confidence = round(float(100 * np.max(prediction)), 2)

        # FIX 3: pass URL path (not filesystem path) to template
        image_url = f"static/uploads/{filename}"

        return render_template(
            'index.html',
            prediction=predicted_class,
            confidence=confidence,
            image=image_url
        )

    except Exception as e:
        # FIX 4: catch any unexpected errors and show them gracefully
        return render_template('index.html', error=f"Error processing image: {str(e)}")

# Run app
if __name__ == "__main__":
    app.run(debug=True)