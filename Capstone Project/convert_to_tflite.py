import os

# -----------------------------------------------------------------------------
# 0. MACOS SINGLE-THREAD & CPU ENVIRONMENT FLAGS (PREVENTS MUTEX DEADLOCKS)
# -----------------------------------------------------------------------------
os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
os.environ["TF_ENABLE_ONEDNN_OPTS"] = "0"
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"

import tensorflow as tf

# Force single-threaded operations inside TensorFlow
tf.config.threading.set_inter_op_parallelism_threads(1)

# -----------------------------------------------------------------------------
# 1. DIRECTORY CONFIGURATION & CREATION
# -----------------------------------------------------------------------------
SOURCE_FOLDERS = ["models", "tuned_models"]
OUTPUT_TFLITE_DIR = "tflite"

# Ensure target tflite output directory exists
os.makedirs(OUTPUT_TFLITE_DIR, exist_ok=True)

# -----------------------------------------------------------------------------
# 2. MODEL CONVERSION PIPELINE
# -----------------------------------------------------------------------------
def convert_keras_to_tflite(keras_path, tflite_path):
    """Loads a Keras model without optimizer state and exports a .tflite binary."""
    print(f"\n🔄 Converting: `{keras_path}` -> `{tflite_path}`...")
    try:
        # compile=False avoids loading C++ optimizer state/mutexes
        model = tf.keras.models.load_model(keras_path, compile=False)
        converter = tf.lite.TFLiteConverter.from_keras_model(model)
        tflite_model = converter.convert()

        with open(tflite_path, "wb") as f:
            f.write(tflite_model)
        print(f"✅ Successfully saved: `{tflite_path}`")
        return True
    except Exception as e:
        print(f"❌ Failed to convert `{keras_path}`: {e}")
        return False

total_converted = 0

for folder in SOURCE_FOLDERS:
    if not os.path.exists(folder):
        print(f"⚠️ Source folder `{folder}` does not exist. Skipping.")
        continue

    print("\n" + "="*70)
    print(f"       PROCESSING KEROS MODELS IN FOLDER: '{folder}'")
    print("="*70)

    # Find all .keras files in the folder
    keras_files = [f for f in os.listdir(folder) if f.endswith(".keras")]

    if not keras_files:
        print(f"No `.keras` files found in `{folder}`.")
        continue

    for filename in keras_files:
        keras_filepath = os.path.join(folder, filename)
        
        # Name output TFLite file with prefix matching its origin folder (e.g., tuned_best_Baseline_UNet.tflite)
        base_name = os.path.splitext(filename)[0]
        
        tflite_filename = f"{base_name}.tflite"
            
        tflite_filepath = os.path.join(OUTPUT_TFLITE_DIR, tflite_filename)

        if convert_keras_to_tflite(keras_filepath, tflite_filepath):
            total_converted += 1

print("\n" + "="*70)
print(f"🎉 CONVERSION COMPLETE: {total_converted} models saved to `{OUTPUT_TFLITE_DIR}/`")
print("="*70)