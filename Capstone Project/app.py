import os

# 1. Environment variables MUST be set before importing TF or Matplotlib
os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
os.environ["TF_ENABLE_ONEDNN_OPTS"] = "0"
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["VECLIB_MAXIMUM_THREADS"] = "1"
os.environ["NUMEXPR_NUM_THREADS"] = "1"
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"

# 2. CRITICAL FOR macOS: Set Matplotlib to non-interactive backend
import matplotlib
matplotlib.use("Agg")

import tensorflow as tf

# 3. Restrict TensorFlow to single-threaded operations to avoid C++ mutex deadlocks
tf.config.threading.set_inter_op_parallelism_threads(1)
tf.config.threading.set_intra_op_parallelism_threads(1)
import streamlit as st
import tensorflow as tf
import numpy as np
from PIL import Image
import matplotlib.pyplot as plt

# -----------------------------------------------------------------------------
# 1. PAGE CONFIGURATION & STYLING
# -----------------------------------------------------------------------------
st.set_page_config(
    page_title="FloodNet Semantic Segmentation",
    page_icon="🌊",
    layout="wide"
)

st.title("🌊 Post-Disaster Flood Area Segmentation")
st.write("Upload aerial drone imagery to generate real-time pixel-level flood disaster assessment masks.")

# -----------------------------------------------------------------------------
# 2. CLASS NAMES AND RGB COLOR PALETTE
# -----------------------------------------------------------------------------
CLASS_NAMES = [
    "Background", "Building-flooded", "Building-non-flooded", 
    "Road-flooded", "Road-non-flooded", "Water", 
    "Tree", "Vehicle", "Pool", "Grass"
]

COLOR_MAP = np.array([
    [0, 0, 0],       # 0: Background (Black)
    [255, 0, 0],     # 1: Building-flooded (Red)
    [180, 0, 0],     # 2: Building-non-flooded (Dark Red)
    [0, 255, 255],   # 3: Road-flooded (Cyan)
    [128, 128, 128], # 4: Road-non-flooded (Gray)
    [0, 0, 255],     # 5: Water (Blue)
    [0, 128, 0],     # 6: Tree (Green)
    [255, 255, 0],   # 7: Vehicle (Yellow)
    [255, 0, 255],   # 8: Pool (Magenta)
    [0, 255, 0]      # 9: Grass (Light Green)
], dtype=np.uint8)

# Dummy custom loss placeholder for model loading
def combined_loss(y_true, y_pred):
    return tf.keras.losses.sparse_categorical_crossentropy(y_true, y_pred)

# -----------------------------------------------------------------------------
# 3. CACHED MODEL LOADING (With compile=False)
# -----------------------------------------------------------------------------
@st.cache_resource
def load_segmentation_model(model_filename):
    """Loads Keras model without training optimizer state to avoid C++ thread locks."""
    try:
        # compile=False prevents initializing unnecessary training optimizer mutexes
        model = tf.keras.models.load_model(model_filename, compile=False)
        return model
    except Exception as e:
        st.error(f"Error loading checkpoint '{model_filename}': {e}")
        return None

# Sidebar Model Selection
st.sidebar.header("⚙️ Model Configuration")
selected_model_name = st.sidebar.selectbox(
    "Select Architecture:",
    ["Baseline U-Net", "MobileNetV2 U-Net", "DeepLabV3+"]
)

model_file_map = {
    "Baseline U-Net": "best_Baseline_UNet.keras",
    "MobileNetV2 U-Net": "best_MobileNetV2_UNet.keras",
    "DeepLabV3+": "best_DeepLabV3_Plus.keras"
}

model_path = model_file_map[selected_model_name]
model = load_segmentation_model(model_path)

if model is not None:
    st.sidebar.success(f"Loaded: `{model_path}`")

# Mask Transparency Slider
alpha = st.sidebar.slider("Mask Overlay Transparency (Alpha)", 0.0, 1.0, 0.45, 0.05)

# -----------------------------------------------------------------------------
# 4. HELPER FUNCTIONS FOR PREPROCESSING & VISUALIZATION
# -----------------------------------------------------------------------------
def decode_mask_to_rgb(mask):
    """Converts 2D class indices (128x128) into 3D RGB color map."""
    return COLOR_MAP[mask]

def preprocess_image(pil_img, target_size=(128, 128)):
    """Preprocesses user uploaded image for Keras model prediction."""
    img_resized = pil_img.resize(target_size)
    img_array = np.array(img_resized) / 255.0  # Normalize to [0, 1]
    
    # Remove alpha channel if RGBA
    if img_array.shape[-1] == 4:
        img_array = img_array[..., :3]
        
    img_tensor = np.expand_dims(img_array, axis=0)  # Shape: (1, 128, 128, 3)
    return img_resized, img_tensor

# -----------------------------------------------------------------------------
# 2. INFERENCE WORKFLOW (Direct __call__ execution)
# -----------------------------------------------------------------------------
if uploaded_file is not None and model is not None:
    # Read and preprocess image
    raw_img = Image.open(uploaded_file).convert("RGB")
    display_img, input_tensor = preprocess_image(raw_img)

    with st.spinner("Running neural network segmentation..."):
        # FIX: Use direct call model(..., training=False) instead of model.predict()
        # This executes synchronously in the main thread without spawning C++ worker threads
        prediction_tensor = model(input_tensor, training=False)
        prediction = prediction_tensor.numpy()
        
        # Get class predictions (shape: 128x128)
        pred_mask = np.argmax(prediction[0], axis=-1)

    # Convert predicted mask to RGB
    rgb_mask = decode_mask_to_rgb(pred_mask)
    
    # Create Blended Overlay Image
    display_np = np.array(display_img)
    overlay_img = (display_np * (1 - alpha) + rgb_mask * alpha).astype(np.uint8)

    # Display Images Side-by-Side
    col1, col2, col3 = st.columns(3)
    with col1:
        st.subheader("📷 Original Aerial Photo")
        st.image(display_img, use_column_width=True)
        
    with col2:
        st.subheader("🎨 Predicted Segmentation Mask")
        st.image(rgb_mask, use_column_width=True)

    with col3:
        st.subheader("🔍 Blended Overlay Map")
        st.image(overlay_img, use_column_width=True)

    # -------------------------------------------------------------------------
    # 6. CLASS DISTRIBUTION STATISTICS & LEGEND
    # -------------------------------------------------------------------------
    st.markdown("---")
    st.subheader("📊 Detected Surface Area Distribution")
    
    unique_classes, counts = np.unique(pred_mask, return_counts=True)
    total_pixels = pred_mask.size
    
    stats = []
    for cls_id, count in zip(unique_classes, counts):
        pct = (count / total_pixels) * 100
        stats.append({
            "Class ID": cls_id,
            "Class Name": CLASS_NAMES[cls_id],
            "Pixel Count": count,
            "Coverage (%)": f"{pct:.2f}%"
        })

    st.dataframe(stats, use_container_width=True)

# -----------------------------------------------------------------------------
# 7. COLOR LEGEND IN SIDEBAR
# -----------------------------------------------------------------------------
st.sidebar.markdown("---")
st.sidebar.subheader("🎨 Color Palette Legend")
for i, name in enumerate(CLASS_NAMES):
    rgb = COLOR_MAP[i]
    hex_color = f"#{rgb[0]:02x}{rgb[1]:02x}{rgb[2]:02x}"
    st.sidebar.markdown(
        f'<span style="color:{hex_color}; font-size: 18px;">■</span> **{i}: {name}**',
        unsafe_allow_html=True
    )