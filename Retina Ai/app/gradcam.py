import tensorflow as tf
import numpy as np
import cv2


# =====================================
# GENERATE GRAD-CAM HEATMAP
# =====================================

def make_gradcam_heatmap(
    img_array,
    model,
    last_conv_layer_name=None,
    predicted_label: str | None = None,
):
    # If no last conv layer provided, find the last 2D conv layer
    if last_conv_layer_name is None:
        for layer in reversed(model.layers):
            class_name = layer.__class__.__name__.lower()
            if "conv" in class_name and "2d" in class_name:
                last_conv_layer_name = layer.name
                break
        if last_conv_layer_name is None:
            raise ValueError("Could not find a 2D conv layer in the model")

    # Build a model that maps the inputs to the activations of the last conv
    # layer as well as the model output
    grad_model = tf.keras.models.Model(
        inputs=model.inputs,
        outputs=[model.get_layer(last_conv_layer_name).output, model.output],
    )

    with tf.GradientTape() as tape:
        conv_outputs, predictions = grad_model(img_array)

        # Determine target score dynamically:
        # - If model outputs a single sigmoid probability, target the predicted
        #   class score (prob or 1-prob depending on which class was predicted)
        # - If model outputs multi-class logits/probs, target argmax class
        preds = predictions
        if preds.shape[-1] == 1:
            score = preds[:, 0]
            # if predicted_label is provided and indicates the negative class,
            # invert the score. Otherwise use score directly (it represents
            # the model's positive-class probability).
            # Heuristic: if score < 0.5, target (1 - score) so heatmap highlights
            # features for the predicted class.
            if float(score[0]) < 0.5:
                loss = 1.0 - score
            else:
                loss = score
        else:
            class_idx = tf.argmax(preds[0])
            loss = preds[:, class_idx]

    grads = tape.gradient(loss, conv_outputs)
    pooled_grads = tf.reduce_mean(grads, axis=(0, 1, 2))

    conv_outputs = conv_outputs[0]

    # Weighted combination of feature maps
    heatmap = conv_outputs @ pooled_grads[..., tf.newaxis]
    heatmap = tf.squeeze(heatmap).numpy()

    # ReLU and normalize
    heatmap = np.maximum(heatmap, 0)
    if np.max(heatmap) > 0:
        heatmap = heatmap / (np.max(heatmap) + 1e-8)

    return heatmap


# =====================================
# OVERLAY HEATMAP
# =====================================

def overlay_heatmap(
    heatmap,
    original_img
):

    # Resize heatmap
    heatmap = cv2.resize(
        heatmap,
        (
            original_img.shape[1],
            original_img.shape[0]
        )
    )

    # Convert to 0-255
    heatmap = np.uint8(
        255 * heatmap
    )

    # Apply colormap
    heatmap = cv2.applyColorMap(
        heatmap,
        cv2.COLORMAP_TURBO
    )

    # Convert BGR to RGB
    heatmap = cv2.cvtColor(
        heatmap,
        cv2.COLOR_BGR2RGB
    )

    # Overlay
    overlay_img = cv2.addWeighted(
        original_img,
        0.6,
        heatmap,
        0.4,
        0
    )

    return heatmap, overlay_img