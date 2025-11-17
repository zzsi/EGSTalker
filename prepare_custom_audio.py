#!/usr/bin/env python3
"""
Prepare custom audio for EGSTalker inference.

This script automates the process of:
1. Truncating audio to a specified duration
2. Extracting DeepSpeech features for the audio

Usage:
    python prepare_custom_audio.py --input data/obama/aud.wav --output test_short --duration 5
"""

import argparse
import os
import subprocess
import sys


def truncate_audio(input_path, output_path, start_time=0, duration=5):
    """Truncate audio using ffmpeg."""
    print(f"Truncating audio: {input_path} -> {output_path}")
    print(f"  Start: {start_time}s, Duration: {duration}s")

    cmd = [
        'ffmpeg',
        '-i', input_path,
        '-ss', str(start_time),
        '-t', str(duration),
        output_path,
        '-y'  # Overwrite output file if exists
    ]

    result = subprocess.run(cmd, capture_output=True, text=True)

    if result.returncode != 0:
        print(f"Error truncating audio: {result.stderr}")
        sys.exit(1)

    print(f"✓ Audio truncated successfully: {output_path}")
    return output_path


def extract_deepspeech_features(wav_path, data_dir):
    """Extract DeepSpeech features for the audio."""
    print(f"\nExtracting DeepSpeech features from: {wav_path}")

    # Get the base name without extension
    wav_basename = os.path.basename(wav_path)

    cmd = [
        'python',
        'data_utils/deepspeech_features/extract_ds_features.py',
        '--input', wav_basename
    ]

    # Change to data directory to run extraction
    original_dir = os.getcwd()
    os.chdir(data_dir)

    result = subprocess.run(cmd, capture_output=True, text=True)

    os.chdir(original_dir)

    if result.returncode != 0:
        print(f"Error extracting DeepSpeech features: {result.stderr}")
        sys.exit(1)

    # The output file is created as <basename>_ds.npy
    output_npy = wav_path.replace('.wav', '_ds.npy')
    print(f"✓ DeepSpeech features extracted: {output_npy}")

    return output_npy


def main():
    parser = argparse.ArgumentParser(
        description='Prepare custom audio for EGSTalker inference',
        formatter_class=argparse.ArgumentDefaultsHelpFormatter
    )
    parser.add_argument(
        '--input',
        type=str,
        required=True,
        help='Path to input audio file (e.g., data/obama/aud.wav)'
    )
    parser.add_argument(
        '--output',
        type=str,
        required=True,
        help='Output filename without extension (e.g., test_short)'
    )
    parser.add_argument(
        '--duration',
        type=float,
        default=5.0,
        help='Duration of the output audio in seconds'
    )
    parser.add_argument(
        '--start',
        type=float,
        default=0.0,
        help='Start time in the input audio (seconds)'
    )

    args = parser.parse_args()

    # Validate input file exists
    if not os.path.exists(args.input):
        print(f"Error: Input file not found: {args.input}")
        sys.exit(1)

    # Determine data directory and output path
    data_dir = os.path.dirname(args.input)
    output_wav = os.path.join(data_dir, f"{args.output}.wav")

    print("=" * 60)
    print("EGSTalker Custom Audio Preparation")
    print("=" * 60)
    print(f"Input audio:  {args.input}")
    print(f"Output name:  {args.output}")
    print(f"Duration:     {args.duration}s")
    print(f"Start time:   {args.start}s")
    print(f"Data dir:     {data_dir}")
    print("=" * 60)

    # Step 1: Truncate audio
    truncate_audio(args.input, output_wav, args.start, args.duration)

    # Step 2: Extract DeepSpeech features
    output_npy = extract_deepspeech_features(output_wav, data_dir)

    print("\n" + "=" * 60)
    print("✓ Audio preparation complete!")
    print("=" * 60)
    print(f"\nGenerated files:")
    print(f"  Audio:    {output_wav}")
    print(f"  Features: {output_npy}")
    print(f"\nTo render with these files, use:")
    print(f"  python render.py -s {data_dir} \\")
    print(f"      --model_path <model_path> \\")
    print(f"      --configs arguments/args.py \\")
    print(f"      --iteration 10000 \\")
    print(f"      --batch 1 \\")
    print(f"      --custom_aud {args.output}_ds.npy \\")
    print(f"      --custom_wav {args.output}.wav \\")
    print(f"      --skip_train --skip_test --skip_video")
    print("=" * 60)


if __name__ == '__main__':
    main()
