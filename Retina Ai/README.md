# Retina AI Project

An end-to-end medical AI system for diabetic retinopathy screening from retinal fundus images.
The project performs binary classification (normal vs disease) and provides Explainable AI
visualizations using Grad-CAM so users can see which retinal regions influenced predictions.

## Why Grad-CAM Matters

Prediction-only outputs are hard to trust in medical workflows. Grad-CAM improves
interpretability by highlighting image regions that contributed to the model decision.
This helps clinicians and users understand model behavior instead of treating the model
as a black box.

## Project Structure

- app/: Streamlit app and inference logic
- models/: Trained model artifacts (.h5)
- notebooks/: Training, preprocessing, and Grad-CAM experiments
- dataset/processed/: Prepared binary dataset (normal, disease)
- outputs/: Graphs, heatmaps, and prediction artifacts

## Application Modules

- app/app.py: Streamlit UI, upload, prediction result, Grad-CAM display
- app/utils.py: Prediction preprocessing and confidence logic
- app/gradcam.py: Grad-CAM heatmap generation and overlay rendering
- app/requirements.txt: Runtime dependencies

## Grad-CAM Pipeline Summary

1. Resize and preprocess image to EfficientNet input format (224x224).
2. Build a temporary model that outputs:
	 - last convolution feature maps
	 - final prediction score
3. Use gradients of prediction score with respect to convolution outputs.
4. Average gradients channel-wise to obtain feature importance weights.
5. Weight feature maps by these importance values to form a heatmap.
6. Remove negative values and normalize the heatmap to [0, 1].
7. Colorize the heatmap and overlay it on the retina image.

## Work Completed

- Dataset prepared and organized into normal and disease categories.
- EfficientNet-based transfer learning pipeline implemented.
- Binary classifier head added (GAP, Dense, Dropout, sigmoid).
- Model training and fine-tuning strategy established with callbacks.
- Trained model exported in H5 format under models/.
- Grad-CAM explainability flow implemented for visual model inspection.
- Streamlit app built for interactive upload, prediction, and visualization.

## Current Capabilities

- Accepts retina fundus images through web UI.
- Predicts normal vs disease class.
- Displays confidence score.
- Generates Grad-CAM attention visualization.
- Shows a short AI explanation for the predicted class.

## Local RAG Assistant

The project now includes a local retrieval-augmented assistant under `backend/rag/`.

- `backend/rag/medical_docs/` stores local `.txt` knowledge files.
- `backend/rag/build_rag.py` builds the Chroma vector store.
- `backend/rag/rag_pipeline.py` retrieves context and generates reports or answers.
- `backend/api.py` exposes `/rag/query` and `/rag/generate_report` for the frontend.

To rebuild the local index after editing docs:

```bash
cd "/Users/venkateshkamble/Desktop/Retina Ai"
.venv/bin/python backend/rag/build_rag.py --docs backend/rag/medical_docs --persist backend/rag/chroma_db
```

The frontend includes a free-text RAG question box plus a clinical report button that both talk to the backend API.

## Notes

- For full Grad-CAM and model inference, TensorFlow must be available in the active Python
	environment.
- If TensorFlow is unavailable, the app can still run with graceful fallback behavior.
