import numpy as np
import cv2

from tensorflow.keras.preprocessing import image
from tensorflow.keras.applications.efficientnet import preprocess_input


# =====================================
# RETINA CROPPING
# =====================================

def crop_retina(img):

    gray = cv2.cvtColor(
        img,
        cv2.COLOR_RGB2GRAY
    )

    _, thresh = cv2.threshold(
        gray,
        10,
        255,
        cv2.THRESH_BINARY
    )

    contours, _ = cv2.findContours(
        thresh,
        cv2.RETR_EXTERNAL,
        cv2.CHAIN_APPROX_SIMPLE
    )

    cnt = max(contours, key=cv2.contourArea)

    x, y, w, h = cv2.boundingRect(cnt)

    crop = img[y:y+h, x:x+w]

    return crop


# =====================================
# PREPROCESS IMAGE
# =====================================

def preprocess_image(uploaded_file):

    # Load image
    img = image.load_img(uploaded_file)

    # Convert to array
    img = image.img_to_array(img)

    # Convert to uint8
    img = img.astype("uint8")

    # Crop retina
    img = crop_retina(img)

    # Resize
    img = cv2.resize(img, (224,224))

    # Save original for display
    original_img = img.copy()

    # Add batch dimension
    img_array = np.expand_dims(
        img,
        axis=0
    )

    # EfficientNet preprocessing
    img_array = preprocess_input(img_array)

    return original_img, img_array


# =====================================
# PREDICTION
# =====================================

def predict_retina(model, img_array):

    prediction = model.predict(img_array)[0][0]

    confidence = float(prediction)

    # IMPORTANT:
    # Change according to your class_indices

    if confidence > 0.5:

        label = "Normal Retina"

    else:

        label = "Diabetic Retinopathy"

    return label, confidence