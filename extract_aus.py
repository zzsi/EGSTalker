#!/usr/bin/env python3
"""Extract facial action units using py-feat"""

import pandas as pd
from feat import Detector
import os

# Initialize the detector with action units
detector = Detector(face_model="retinaface", au_model="xgb")

# Path to the video
video_path = "/home/ubuntu/zz/EGSTalker/data/obama/obama.mp4"
output_path = "/home/ubuntu/zz/EGSTalker/data/obama/au.csv"

print(f"Processing video: {video_path}")
print("Extracting facial action units...")

# Detect features in the video
results = detector.detect_video(video_path)

# Extract AU columns - py-feat outputs AU01 through AU45
# We need AU45_r (blink intensity)
au_columns = [col for col in results.aus.columns if col.startswith('AU')]

# Create a dataframe with all AUs
aus_df = results.aus[au_columns]

# Rename to match expected format (AU45 -> AU45_r)
aus_df = aus_df.rename(columns=lambda x: x + '_r' if not x.endswith('_r') else x)

# Save to CSV
aus_df.to_csv(output_path, index=False)

print(f"Saved action units to: {output_path}")
print(f"Total frames processed: {len(aus_df)}")
print(f"Available AUs: {aus_df.columns.tolist()}")
