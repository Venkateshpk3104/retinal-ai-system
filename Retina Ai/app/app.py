import streamlit as st

from tensorflow.keras.models import load_model

from utils import preprocess_image
from utils import predict_retina

from gradcam import make_gradcam_heatmap
from gradcam import overlay_heatmap


# =====================================
# PAGE CONFIG
# =====================================

st.set_page_config(
    page_title="Retina AI",
    layout="wide"
)

st.title(
    "Diabetic Retinopathy Detection"
)

st.write(
    "Upload a retina image to generate prediction and Grad-CAM visualization"
)

# =====================================
# LOAD MODEL
# =====================================

@st.cache_resource
def load_ai_model():

    model = load_model(
        "models/efficientnet_model.h5"
    )

    return model

model = load_ai_model()

# =====================================
# FILE UPLOADER
# =====================================

uploaded_file = st.file_uploader(
    "Upload Retina Image",
    type=["jpg", "jpeg", "png"]
)

# =====================================
# MAIN PIPELINE
# =====================================

if uploaded_file is not None:

    # Preprocess
    original_img, img_array = preprocess_image(
        uploaded_file
    )

    # Prediction
    label, confidence = predict_retina(
        model,
        img_array
    )

    # Grad-CAM
    heatmap = make_gradcam_heatmap(
        img_array,
        model,
        last_conv_layer_name="top_conv"
    )

    # Overlay
    heatmap_img, overlay_img = overlay_heatmap(
        heatmap,
        original_img
    )

    # =====================================
    # PREDICTION DISPLAY
    # =====================================

    st.subheader("Prediction")

    if label == "Diabetic Retinopathy":

        st.error(
            f"{label} ({(1-confidence)*100:.2f}%)"
        )

    else:

        st.success(
            f"{label} ({confidence*100:.2f}%)"
        )

    st.write(
        f"Raw Prediction Score: {confidence:.6f}"
    )

    # =====================================
    # IMAGE DISPLAY
    # =====================================

    col1, col2, col3 = st.columns(3)

    with col1:

        st.image(
            original_img,
            caption="Original Retina",
            use_container_width=True
        )

    with col2:

        st.image(
            heatmap_img,
            caption="Grad-CAM Heatmap",
            use_container_width=True
        )

    with col3:

        st.image(
            overlay_img,
            caption="Overlay Visualization",
            use_container_width=True
        )

    # =====================================
    # AI EXPLANATION
    # =====================================

    st.subheader("AI Explanation")

    if label == "Diabetic Retinopathy":

        st.write("""
        The model detected retinal abnormalities associated with diabetic retinopathy.

        The Grad-CAM visualization highlights important retinal regions influencing prediction.

        Recommendation:
        Consult an ophthalmologist for detailed retinal examination.
        """)

    else:

        st.write("""
        The retina appears normal with no major diabetic retinopathy indicators detected.

        The highlighted regions indicate areas analyzed by the model.
        """)