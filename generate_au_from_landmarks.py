#!/usr/bin/env python3
"""Generate AU45_r (blink) from existing facial landmarks"""

import pandas as pd
import numpy as np
import torch
import os

# Load the existing track_params.pt which contains facial landmarks
track_params_path = "/home/ubuntu/zz/EGSTalker/data/obama/track_params.pt"
output_path = "/home/ubuntu/zz/EGSTalker/data/obama/au.csv"

print(f"Loading track params from: {track_params_path}")
track_params = torch.load(track_params_path)

# Get number of frames
if 'flame' in track_params:
    num_frames = len(track_params['flame'])
elif 'lmk' in track_params:
    num_frames = len(track_params['lmk'])
else:
    # Fallback: count number of ori_imgs
    import glob
    ori_imgs = glob.glob("/home/ubuntu/zz/EGSTalker/data/obama/ori_imgs/*.jpg")
    num_frames = len(ori_imgs)

print(f"Number of frames: {num_frames}")

# Extract landmarks if available
au45_values = []

if 'lmk' in track_params:
    landmarks = track_params['lmk']
    print(f"Landmarks shape: {landmarks.shape if hasattr(landmarks, 'shape') else len(landmarks)}")

    # Calculate blink values from eyelid distance
    # Facial landmarks typically have eyelid points
    # Eye aspect ratio (EAR) can be used as proxy for blink
    for i in range(num_frames):
        if isinstance(landmarks, torch.Tensor):
            lmk = landmarks[i].cpu().numpy() if landmarks[i].is_cuda else landmarks[i].numpy()
        else:
            lmk = landmarks[i]

        # Estimate eye openness based on landmark variance in Y direction
        # Lower variance = more closed eyes
        # This is a simplified approach
        if len(lmk) > 36:  # Assuming 68 landmarks format
            # Left eye landmarks (typically points 36-41)
            # Right eye landmarks (typically points 42-47)
            try:
                left_eye = lmk[36:42]
                right_eye = lmk[42:48]

                # Calculate eye aspect ratio (EAR)
                def eye_aspect_ratio(eye):
                    # Vertical distances
                    v1 = np.linalg.norm(eye[1] - eye[5])
                    v2 = np.linalg.norm(eye[2] - eye[4])
                    # Horizontal distance
                    h = np.linalg.norm(eye[0] - eye[3])
                    ear = (v1 + v2) / (2.0 * h)
                    return ear

                left_ear = eye_aspect_ratio(left_eye)
                right_ear = eye_aspect_ratio(right_eye)
                ear = (left_ear + right_ear) / 2.0

                # Convert EAR to AU45 scale (0-5, where higher = more closed)
                # EAR typically ranges from ~0.1 (closed) to ~0.3 (open)
                # Invert and scale to AU45 range
                au45 = max(0, min(5, (0.3 - ear) * 10))
                au45_values.append(au45)
            except:
                # If calculation fails, use neutral value
                au45_values.append(0.5)
        else:
            # If not enough landmarks, use neutral value
            au45_values.append(0.5)
else:
    print("No landmarks found, generating neutral AU45 values")
    # Generate neutral/average blink values if no landmarks available
    # Use small variations to simulate natural blinking
    np.random.seed(42)
    au45_values = 0.3 + 0.2 * np.random.randn(num_frames)
    au45_values = np.clip(au45_values, 0, 5)

# Create DataFrame
au_df = pd.DataFrame({
    'AU45_r': au45_values
})

# Save to CSV
au_df.to_csv(output_path, index=False)

print(f"Saved AU data to: {output_path}")
print(f"AU45_r statistics:")
print(au_df['AU45_r'].describe())
