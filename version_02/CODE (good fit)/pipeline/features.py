# Step 5 — Extract Mel Spectrograms and save as image arrays for Transfer Learning.

import cv2
import librosa
import numpy as np
import pandas as pd
from tqdm import tqdm
from pathlib import Path

from .config import BASE_DIR, PROCESSED_DIR, METADATA_FILE, TARGET_SR

def run():

    print("  STEP 5 — Extracting Mel Spectrograms for Transfer Learning")
    
    # Load metadata

    if not METADATA_FILE.exists():
        raise FileNotFoundError(f"Metadata file not found at {METADATA_FILE}. Run metadata step first.")
        
    df = pd.read_excel(METADATA_FILE)
    
    X_features = []
    y_emotion = []
    y_language = []
    
    # Spectrogram parameters

    n_mels = 128
    img_size = (224, 224) # Standard size for ResNet/MobileNet
    
    for idx, row in tqdm(df.iterrows(), total=len(df), desc="  Generating Specs"):
        file_path = BASE_DIR / row['file_path']
        
        # 1. Load audio

        y, sr = librosa.load(str(file_path), sr=TARGET_SR)
        
        # 2. Extract Mel Spectrogram

        S = librosa.feature.melspectrogram(y=y, sr=sr, n_mels=n_mels, fmax=8000)
        S_dB = librosa.power_to_db(S, ref=np.max)
        
        # 3. Normalize to 0-255 for image format

        S_normalized = cv2.normalize(S_dB, None, alpha=0, beta=255, norm_type=cv2.NORM_MINMAX, dtype=cv2.CV_8U)
        
        # 4. Resize to 224x224

        img_resized = cv2.resize(S_normalized, img_size, interpolation=cv2.INTER_CUBIC)
        
        # 5. Convert to 3-channel RGB (required for pre-trained ImageNet models)

        img_rgb = cv2.cvtColor(img_resized, cv2.COLOR_GRAY2RGB)
        
        X_features.append(img_rgb)
        
        # 6. Append labels

        y_emotion.append(row['label']) # 0 to 5 based on LABEL_MAP
        y_language.append(1 if row['language'] == 'urdu' else 0) # Binary: English=0, Urdu=1
        
    # Convert lists to numpy arrays and normalize pixel values to [0, 1]

    # Save as uint8 (0-255) to allow Transfer Learning models to apply their own specific preprocessing
    X_features = np.array(X_features, dtype=np.uint8)
    y_emotion = np.array(y_emotion, dtype=np.int32)
    y_language = np.array(y_language, dtype=np.int32)
    
    # Save arrays directly into the processed dataset folder
    
    np.save(PROCESSED_DIR / 'X_features.npy', X_features)
    np.save(PROCESSED_DIR / 'y_emotion.npy', y_emotion)
    np.save(PROCESSED_DIR / 'y_language.npy', y_language)
    
    print(f"  ✓ Saved X_features.npy shape: {X_features.shape}")
    print(f"  ✓ Saved y_emotion.npy shape:  {y_emotion.shape}")
    print(f"  ✓ Saved y_language.npy shape: {y_language.shape}")

if __name__ == "__main__":
    run()