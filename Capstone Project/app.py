import os
import glob
import numpy as np
import pandas as pd
import tensorflow as tf
from PIL import Image
import streamlit as st

# -----------------------------------------------------------------------------
# 0. MACOS & TENSORFLOW THREAD SAFETY SETTINGS (PREVENTS MUTEX DEADLOCKS)
# -----------------------------------------------------------------------------
os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
os.environ["TF_ENABLE_ONEDNN_OPTS"] = "0"
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"

tf.config.threading.set_inter_op_parallelism_threads(1)
tf.config.threading.set_intra_op_parallelism_threads(1)

# -----------------------------------------------------------------------------
# 1. STREAMLIT PAGE CONFIGURATION
# -----------------------------------------------------------------------------
st.set_page_config(
    page_title="FloodNet Semantic Segmentation Studio",
    page_icon="🌊",
    layout="wide"
)

st.title("🌊 FloodNet Post-Disaster Segmentation Studio")
st.markdown(
    "Upload aerial drone imagery to generate real-time segmentation masks and compare predictions "
    "across **Standard** and **Hyperparameter-Tuned** models trained on the **FloodNet** dataset."
)

# -----------------------------------------------------------------------------
# 2. FLOODNET 10-CLASS DEFINITIONS & RGB COLOR PALETTE
# -----------------------------------------------------------------------------
CLASS_NAMES = [
    "Background",
    "Building-flooded",
    "Building-non-flooded",
    "Road-flooded",
    "Road-non-flooded",
    "Water",
    "Tree",
    "Vehicle",
    "Pool",
    "Grass"
]

COLOR_MAP = np.array([
    [0, 0, 0],          # 0: Background (Black)
    [255, 0, 0],        # 1: Building-flooded (Red)
    [139, 0, 0],        # 2: Building-non-flooded (Dark Red)
    [0, 255, 255],      # 3: Road-flooded (Cyan)
    [128, 128, 128],    # 4: Road-non-flooded (Gray)
    [0, 0, 255],        # 5: Water (Blue)
    [0, 128, 0],        # 6: Tree (Green)
    [255, 255, 0],      # 7: Vehicle (Yellow)
    [255, 0, 255],      # 8: Pool (Magenta)
    [144, 238, 144]     # 9: Grass (Light Green)
], dtype=np.uint8)

# -----------------------------------------------------------------------------
# 3. DYNAMIC TFLITE MODEL DISCOVERY & INFERENCE HELPERS
# -----------------------------------------------------------------------------
TFLITE_DIR = "tflite"

@st.cache_resource
def load_tflite_interpreter(tflite_filepath):
    """Loads and caches TFLite interpreters for fast, thread-safe CPU inference."""
    try:
        interpreter = tf.lite.Interpreter(model_path=tflite_filepath)
        interpreter.allocate_tensors()
        return interpreter
    except Exception as e:
        st.error(f"Error loading TFLite model at `{tflite_filepath}`: {e}")
        return None

def discover_tflite_models(directory=TFLITE_DIR):
    """Scans the tflite folder and creates user-friendly labels for all 6 models."""
    if not os.path.exists(directory):
        return {}

    files = glob.glob(os.path.join(directory, "*.tflite"))
    model_map = {}
    
    for filepath in sorted(files):
        filename = os.path.basename(filepath)
        clean_name = filename.replace(".tflite", "").replace("_best", "").replace("best_", "")
        
        # Distinguish tuned vs standard models cleanly in UI
        if filename.startswith("tuned_"):
            formatted_label = f"⚡ Tuned: {clean_name.replace('tuned_', '').replace('_', ' ').title()}"
        else:
            formatted_label = f"🔹 Standard: {clean_name.replace('_', ' ').title()}"
            
        model_map[formatted_label] = filepath

    return model_map

def run_tflite_inference(interpreter, input_tensor):
    """Executes a forward pass using TFLite interpreter."""
    input_details = interpreter.get_input_details()
    output_details = interpreter.get_output_details()
    
    interpreter.set_tensor(input_details[0]['index'], input_tensor.astype(np.float32))
    interpreter.invoke()
    return interpreter.get_tensor(output_details[0]['index'])

def preprocess_image(pil_img, target_size=(128, 128)):
    """Resizes and normalizes image to tensor shape (1, 128, 128, 3)."""
    img_resized = pil_img.resize(target_size)
    img_array = np.array(img_resized, dtype=np.float32) / 255.0
    if img_array.shape[-1] == 4:
        img_array = img_array[..., :3]
    return img_resized, np.expand_dims(img_array, axis=0)

def decode_mask_to_rgb(mask_2d):
    """Maps 2D class predictions into a 3D RGB color map."""
    return COLOR_MAP[mask_2d]

# -----------------------------------------------------------------------------
# 4. SIDEBAR CONTROLS & MODEL SELECTION
# -----------------------------------------------------------------------------
st.sidebar.header("⚙️ Application Mode")

available_models = discover_tflite_models()

if not available_models:
    st.sidebar.error(f"⚠️ No `.tflite` models found in `{TFLITE_DIR}/`. Please run the conversion script.")

app_mode = st.sidebar.radio(
    "Select Mode:",
    ["Single Model Analysis", "Multi-Model Comparison"]
)

st.sidebar.markdown("---")
st.sidebar.header("🎯 Model Selection")

if app_mode == "Single Model Analysis":
    selected_label = st.sidebar.selectbox(
        "Choose Model Architecture:",
        options=list(available_models.keys()) if available_models else []
    )
    selected_models = [selected_label] if selected_label else []
else:
    selected_models = st.sidebar.multiselect(
        "Select Models to Compare (Up to 6):",
        options=list(available_models.keys()),
        default=list(available_models.keys())[:2] if len(available_models) >= 2 else list(available_models.keys())
    )

alpha = st.sidebar.slider("Mask Overlay Transparency (Alpha)", 0.0, 1.0, 0.45, 0.05)

st.sidebar.markdown("---")
st.sidebar.subheader("🎨 Class Legend")
for i, name in enumerate(CLASS_NAMES):
    rgb = COLOR_MAP[i]
    hex_color = f"#{rgb[0]:02x}{rgb[1]:02x}{rgb[2]:02x}"
    st.sidebar.markdown(
        f'<span style="color:{hex_color}; font-size: 18px;">■</span> **{i}: {name}**',
        unsafe_allow_html=True
    )

# -----------------------------------------------------------------------------
# 5. MAIN INFERENCE & COMPARISON WORKFLOW
# -----------------------------------------------------------------------------
uploaded_file = st.file_uploader(
    "Upload an aerial drone image (JPG, JPEG, PNG)...", 
    type=["jpg", "jpeg", "png"]
)

if uploaded_file is not None:
    if not selected_models:
        st.warning("⚠️ Please select at least one model from the sidebar.")
    else:
        raw_img = Image.open(uploaded_file).convert("RGB")
        display_img, input_tensor = preprocess_image(raw_img)

        # Execute inference for all selected models
        results = {}
        with st.spinner(f"Running segmentation inference on {len(selected_models)} model(s)..."):
            for label in selected_models:
                filepath = available_models[label]
                interpreter = load_tflite_interpreter(filepath)
                if interpreter is not None:
                    output_data = run_tflite_inference(interpreter, input_tensor)
                    pred_mask = np.argmax(output_data, axis=-1)[0]  # Shape: (128, 128)
                    rgb_mask = decode_mask_to_rgb(pred_mask)
                    display_np = np.array(display_img)
                    overlay_img = (display_np * (1.0 - alpha) + rgb_mask * alpha).astype(np.uint8)

                    # Calculate per-class coverage percentages
                    unique_cls, counts = np.unique(pred_mask, return_counts=True)
                    pct_map = {cls_id: (cnt / pred_mask.size) * 100.0 for cls_id, cnt in zip(unique_cls, counts)}

                    results[label] = {
                        "mask": pred_mask,
                        "rgb_mask": rgb_mask,
                        "overlay": overlay_img,
                        "pct_map": pct_map
                    }

        # ---------------------------------------------------------------------
        # DISPLAY MODE 1: SINGLE MODEL ANALYSIS
        # ---------------------------------------------------------------------
        if app_mode == "Single Model Analysis":
            label = selected_models[0]
            res = results[label]

            col1, col2, col3 = st.columns(3)
            with col1:
                st.subheader("📷 Original Photo")
                st.image(display_img, use_container_width=True)
            with col2:
                st.subheader("🎨 Predicted Mask")
                st.image(res["rgb_mask"], use_container_width=True)
            with col3:
                st.subheader("🔍 Blended Overlay Map")
                st.image(res["overlay"], use_container_width=True)

            st.markdown("---")
            st.subheader(f"📊 Surface Area Distribution ({label})")
            
            stats_data = []
            for i, name in enumerate(CLASS_NAMES):
                pct = res["pct_map"].get(i, 0.0)
                stats_data.append({
                    "Class ID": i,
                    "Class Name": name,
                    "Coverage (%)": f"{pct:.2f}%"
                })
            st.dataframe(pd.DataFrame(stats_data), use_container_width=True)

        # ---------------------------------------------------------------------
        # DISPLAY MODE 2: MULTI-MODEL COMPARISON
        # ---------------------------------------------------------------------
        else:
            st.subheader(f"🔍 Multi-Model Comparison ({len(results)} Selected)")

            # Input Reference Image Top Banner
            st.image(display_img, caption="Input Aerial Photo (Resized 128x128)", width=250)
            st.markdown("---")

            # Dynamic Columns for Side-by-Side Comparison
            cols = st.columns(len(results))
            for idx, (label, res) in enumerate(results.items()):
                with cols[idx]:
                    st.markdown(f"#### {label}")
                    st.image(res["overlay"], caption="Blended Overlay Map", use_container_width=True)
                    st.image(res["rgb_mask"], caption="Raw Segmentation Mask", use_container_width=True)

            # Consolidated Comparative Surface Area Table
            st.markdown("---")
            st.subheader("📊 Comparative Class Surface Area Coverage (%)")

            comp_rows = []
            for i, name in enumerate(CLASS_NAMES):
                row = {"Class ID": i, "Class Name": name}
                for label in selected_models:
                    if label in results:
                        pct = results[label]["pct_map"].get(i, 0.0)
                        row[label] = f"{pct:.2f}%"
                comp_rows.append(row)

            df_comp = pd.DataFrame(comp_rows)
            st.dataframe(df_comp, use_container_width=True)

else:
    st.info("💡 Upload an aerial photograph above to analyze or compare model predictions.")