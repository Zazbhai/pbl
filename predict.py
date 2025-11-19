import gradio as gr
import numpy as np
import cv2
import tensorflow as tf
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing import image
from PIL import Image

# -----------------------------
# Auto-detect last conv layer
# -----------------------------
def get_last_conv_layer(model):
    for layer in reversed(model.layers):
        try:
            if len(layer.output.shape) == 4:  # Conv layers give (B, H, W, C)
                return layer.name
        except Exception:
            continue
    raise ValueError("No convolutional layer found in model.")

# -----------------------------
# Load Model
# -----------------------------
model = load_model("attention_cnn_model.h5", compile=False)
print("Model loaded.")
model.summary()
last_conv_layer_name = get_last_conv_layer(model)
print("Using last conv layer for Grad-CAM:", last_conv_layer_name)

class_names = ['Alambadi Cow', 'Amritmahal Cow', 'Banni Buffalo', 'Bargur Cow', 'Dangi Cow', 'Deoni Cow', 'Gir Cow',
               'Hallikar Cow', 'Jaffrabadi Buffalo', 'Kangayam Cow', 'Kankrej Cow', 'Kasaragod Cow', 'Kenkatha Cow',
               'Kherigarh Cow', 'Malnad gidda Cow', 'Mehsana Buffalo', 'Nagori Cow', 'Nagpuri Buffalo',
               'Nili ravi Buffalo', 'Nimari Cow', 'Pulikulam Cow', 'Rathi Cow', 'Sahiwal Cow', 'Shurti Buffalo',
               'Tharparkar Cow', 'Umblachery Cow']

# -----------------------------
# Grad-CAM Implementation
# -----------------------------
def make_gradcam_heatmap(img_array, model, last_conv_layer_name, pred_index=None):
    grad_model = tf.keras.models.Model(
        [model.inputs],
        [model.get_layer(last_conv_layer_name).output, model.output]
    )
    with tf.GradientTape() as tape:
        conv_outputs, predictions = grad_model(img_array)
        if pred_index is None:
            pred_index = tf.argmax(predictions[0])
        class_channel = predictions[:, pred_index]

    grads = tape.gradient(class_channel, conv_outputs)
    pooled_grads = tf.reduce_mean(grads, axis=(0, 1, 2))

    conv_outputs = conv_outputs[0]
    heatmap = conv_outputs @ pooled_grads[..., tf.newaxis]
    heatmap = tf.squeeze(heatmap)
    heatmap = tf.maximum(heatmap, 0) / tf.math.reduce_max(heatmap)
    return heatmap.numpy(), predictions

def apply_gradcam_with_edges(img, heatmap, alpha=0.5):
    heatmap = cv2.resize(heatmap, (img.size[0], img.size[1]))
    heatmap = np.uint8(255 * heatmap)
    heatmap_colored = cv2.applyColorMap(heatmap, cv2.COLORMAP_JET)

    img_bgr = cv2.cvtColor(np.array(img), cv2.COLOR_RGB2BGR)
    superimposed = cv2.addWeighted(img_bgr, 0.6, heatmap_colored, alpha, 0)

    # Canny edges
    edges = cv2.Canny(cv2.cvtColor(np.array(img), cv2.COLOR_RGB2GRAY), 100, 200)
    edges_colored = cv2.cvtColor(edges, cv2.COLOR_GRAY2BGR)
    combined = cv2.addWeighted(superimposed, 0.9, edges_colored, 0.3, 0)

    return cv2.cvtColor(combined, cv2.COLOR_BGR2RGB)

# -----------------------------
# Combined Function for Gradio
# -----------------------------
def explain(img):
    img_resized = img.resize((224, 224))
    img_array = image.img_to_array(img_resized) / 255.0
    img_array = np.expand_dims(img_array, axis=0)

    heatmap, predictions = make_gradcam_heatmap(img_array, model, last_conv_layer_name)
    idx = np.argmax(predictions[0])
    label = class_names[idx]
    confidence = predictions[0][idx] * 100

    gradcam_img = apply_gradcam_with_edges(img_resized, heatmap)

    return f"Prediction: {label} ({confidence:.2f}%)", gradcam_img

# -----------------------------
# Gradio Interface
# -----------------------------
iface = gr.Interface(
    fn=explain,
    inputs=gr.Image(type="pil"),
    outputs=[
        "text",
        gr.Image(type="numpy", label="Grad-CAM + Canny")
    ],
    title="Cattle/Buffalo Breed Recognition with Grad-CAM Explainability",
    description="Upload an image. The model predicts the breed and shows Grad-CAM + Canny edge overlay."
)

iface.launch()
