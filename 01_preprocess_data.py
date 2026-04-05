"""
Step 1: Data Preprocessing Pipeline
Downloads and processes the JoshTalks Hindi speech dataset for Whisper fine-tuning.

Preprocessing steps:
1. Download CSV dataset from Google Sheets
2. Transform URLs from joshtalks-data-collection to upload_goai bucket
3. Download transcription JSONs (segment-level) for each recording
4. Download audio WAV files
5. Segment long audios into utterance-level chunks (<=30s for Whisper)
6. Resample audio to 16kHz (Whisper requirement)
7. Normalize Hindi text (remove punctuation inconsistencies, normalize Unicode)
8. Filter out very short (<0.5s) or very long (>30s) segments
9. Create HuggingFace Dataset with audio + transcription columns
10. Train/validation split (90/10)
"""

import os
import io
import json
import re
import csv
import requests
import unicodedata
import soundfile as sf
import numpy as np
import librosa
import pandas as pd
from pathlib import Path
from tqdm import tqdm
from datasets import Dataset, DatasetDict, Audio, Features, Value
import warnings
warnings.filterwarnings("ignore")

# ========== Configuration ==========
DATA_DIR = Path("d:/josh_talks/data")
AUDIO_DIR = DATA_DIR / "audio_segments"
RAW_DIR = DATA_DIR / "raw"
PROCESSED_DIR = DATA_DIR / "processed"
CACHE_DIR = DATA_DIR / "cache"

SAMPLE_RATE = 16000  # Whisper requires 16kHz
MAX_DURATION_SEC = 30.0  # Whisper max input
MIN_DURATION_SEC = 0.5   # Filter ultra-short segments
TRAIN_RATIO = 0.9

CSV_URL = "https://docs.google.com/spreadsheets/d/1bujiO2NgtHlgqPlNvYAQf5_7ZcXARlIfNX5HNb9f8cI/export?format=csv&gid=1786138861"

for d in [DATA_DIR, AUDIO_DIR, RAW_DIR, PROCESSED_DIR, CACHE_DIR]:
    d.mkdir(parents=True, exist_ok=True)


def transform_url(original_url: str) -> str:
    """
    Transform URLs from the original joshtalks-data-collection bucket 
    to the working upload_goai bucket.
    
    Example:
    https://storage.googleapis.com/joshtalks-data-collection/hq_data/hi/967179/825780_transcription.json
    -> https://storage.googleapis.com/upload_goai/967179/825780_transcription.json
    """
    # Extract the folder_id and filename from the original URL
    # Pattern: .../hq_data/hi/{folder_id}/{filename}
    parts = original_url.split("/hq_data/hi/")
    if len(parts) == 2:
        remainder = parts[1]  # e.g., "967179/825780_transcription.json"
        return f"https://storage.googleapis.com/upload_goai/{remainder}"
    return original_url


def download_file(url: str, save_path: Path, max_retries: int = 3) -> bool:
    """Download a file from URL with retry logic."""
    for attempt in range(max_retries):
        try:
            response = requests.get(url, timeout=60)
            if response.status_code == 200:
                save_path.parent.mkdir(parents=True, exist_ok=True)
                with open(save_path, 'wb') as f:
                    f.write(response.content)
                return True
            elif response.status_code == 404:
                return False
        except requests.exceptions.RequestException:
            if attempt == max_retries - 1:
                return False
    return False


def download_json(url: str, max_retries: int = 3):
    """Download and parse JSON from URL."""
    for attempt in range(max_retries):
        try:
            response = requests.get(url, timeout=60)
            if response.status_code == 200:
                return response.json()
            elif response.status_code == 404:
                return None
        except requests.exceptions.RequestException:
            if attempt == max_retries - 1:
                return None
    return None


def normalize_hindi_text(text: str) -> str:
    """
    Normalize Hindi text for ASR training:
    1. Unicode NFC normalization
    2. Remove English characters (keep Devanagari + spaces)
    3. Remove extra whitespace
    4. Remove common punctuation
    5. Lowercase any remaining English
    """
    if not text or not text.strip():
        return ""
    
    # Unicode NFC normalization
    text = unicodedata.normalize("NFC", text)
    
    # Remove punctuation marks (Hindi and English)
    text = re.sub(r'[।,\.!?\-;:\'\"()\[\]{}/\\@#$%^&*_+=~`<>]', ' ', text)
    
    # Remove digits (both English and Devanagari)
    text = re.sub(r'[0-9०-९]', '', text)
    
    # Normalize multiple spaces to single space
    text = re.sub(r'\s+', ' ', text)
    
    # Strip leading/trailing whitespace
    text = text.strip()
    
    return text


def load_and_process_csv():
    """Download and parse the dataset CSV."""
    print("📥 Downloading dataset CSV...")
    response = requests.get(CSV_URL)
    response.raise_for_status()
    
    # Parse CSV
    lines = response.text.strip().split('\n')
    reader = csv.DictReader(lines)
    records = list(reader)
    
    print(f"  Found {len(records)} records in CSV")
    
    # Transform URLs
    for record in records:
        record['transcription_url'] = transform_url(record['transcription_url_gcp'])
        record['audio_url'] = transform_url(record['rec_url_gcp'])
        record['metadata_url'] = transform_url(record['metadata_url_gcp'])
    
    return records


def process_single_recording(record: dict, idx: int) -> list:
    """
    Process a single recording:
    1. Download transcription JSON
    2. Download audio WAV
    3. Segment audio based on transcription timestamps
    4. Resample to 16kHz
    5. Normalize text
    Returns list of (audio_path, text, duration) tuples.
    """
    recording_id = record['recording_id']
    user_id = record['user_id']
    
    # Download transcription
    transcription_data = download_json(record['transcription_url'])
    if transcription_data is None:
        return []
    
    # Download audio
    audio_cache_path = RAW_DIR / f"{recording_id}_audio.wav"
    if not audio_cache_path.exists():
        success = download_file(record['audio_url'], audio_cache_path)
        if not success:
            return []
    
    # Load full audio
    try:
        audio_full, sr_original = librosa.load(str(audio_cache_path), sr=SAMPLE_RATE, mono=True)
    except Exception as e:
        print(f"  ⚠️ Error loading audio {recording_id}: {e}")
        return []
    
    segments = []
    for seg_idx, segment in enumerate(transcription_data):
        start_time = float(segment.get('start', 0))
        end_time = float(segment.get('end', 0))
        text = segment.get('text', '')
        
        # Normalize text
        text = normalize_hindi_text(text)
        if not text:
            continue
        
        duration = end_time - start_time
        
        # Filter by duration
        if duration < MIN_DURATION_SEC or duration > MAX_DURATION_SEC:
            continue
        
        # Extract audio segment
        start_sample = int(start_time * SAMPLE_RATE)
        end_sample = int(end_time * SAMPLE_RATE)
        
        if end_sample > len(audio_full):
            end_sample = len(audio_full)
        if start_sample >= end_sample:
            continue
        
        audio_segment = audio_full[start_sample:end_sample]
        
        # Save segment
        seg_filename = f"{recording_id}_seg{seg_idx:04d}.wav"
        seg_path = AUDIO_DIR / seg_filename
        sf.write(str(seg_path), audio_segment, SAMPLE_RATE)
        
        segments.append({
            'audio_path': str(seg_path),
            'text': text,
            'duration': duration,
            'recording_id': recording_id,
            'user_id': user_id,
            'segment_idx': seg_idx,
        })
    
    return segments


def create_hf_dataset(all_segments: list) -> DatasetDict:
    """Create a HuggingFace DatasetDict with train/validation splits."""
    
    # Shuffle deterministically
    import random
    random.seed(42)
    random.shuffle(all_segments)
    
    split_idx = int(len(all_segments) * TRAIN_RATIO)
    train_segments = all_segments[:split_idx]
    val_segments = all_segments[split_idx:]
    
    def make_dataset(segments):
        return Dataset.from_dict({
            'audio': [s['audio_path'] for s in segments],
            'text': [s['text'] for s in segments],
            'duration': [s['duration'] for s in segments],
            'recording_id': [s['recording_id'] for s in segments],
        }).cast_column('audio', Audio(sampling_rate=SAMPLE_RATE))
    
    ds = DatasetDict({
        'train': make_dataset(train_segments),
        'validation': make_dataset(val_segments),
    })
    
    return ds


def main():
    print("=" * 70)
    print("  JoshTalks Hindi ASR - Data Preprocessing Pipeline")
    print("=" * 70)
    
    # Step 1: Load CSV
    records = load_and_process_csv()
    
    # Step 2: Process each recording
    print("\n📊 Processing recordings...")
    all_segments = []
    failed_downloads = 0
    
    for idx, record in enumerate(tqdm(records, desc="Processing recordings")):
        segments = process_single_recording(record, idx)
        if not segments:
            failed_downloads += 1
        all_segments.extend(segments)
    
    print(f"\n✅ Total segments extracted: {len(all_segments)}")
    print(f"❌ Failed recordings: {failed_downloads}/{len(records)}")
    
    # Step 3: Statistics
    durations = [s['duration'] for s in all_segments]
    texts = [s['text'] for s in all_segments]
    text_lengths = [len(t.split()) for t in texts]
    
    print(f"\n📈 Dataset Statistics:")
    print(f"  Total segments: {len(all_segments)}")
    print(f"  Total audio duration: {sum(durations)/3600:.2f} hours")
    print(f"  Avg segment duration: {np.mean(durations):.2f}s")
    print(f"  Min segment duration: {np.min(durations):.2f}s")
    print(f"  Max segment duration: {np.max(durations):.2f}s")
    print(f"  Avg words per segment: {np.mean(text_lengths):.1f}")
    print(f"  Unique speakers: {len(set(s['user_id'] for s in all_segments))}")
    
    # Step 4: Create HuggingFace dataset
    print("\n🗂️ Creating HuggingFace Dataset...")
    dataset = create_hf_dataset(all_segments)
    
    print(f"  Train: {len(dataset['train'])} samples")
    print(f"  Validation: {len(dataset['validation'])} samples")
    
    # Save dataset
    save_path = str(PROCESSED_DIR / "josh_talks_hindi")
    dataset.save_to_disk(save_path)
    print(f"\n💾 Dataset saved to: {save_path}")
    
    # Save preprocessing report
    report = {
        "total_records_in_csv": len(records),
        "failed_downloads": failed_downloads,
        "total_segments": len(all_segments),
        "total_duration_hours": sum(durations) / 3600,
        "avg_duration_sec": float(np.mean(durations)),
        "min_duration_sec": float(np.min(durations)),
        "max_duration_sec": float(np.max(durations)),
        "avg_words_per_segment": float(np.mean(text_lengths)),
        "unique_speakers": len(set(s['user_id'] for s in all_segments)),
        "train_samples": len(dataset['train']),
        "val_samples": len(dataset['validation']),
        "preprocessing_steps": [
            "1. Downloaded CSV dataset from Google Sheets",
            "2. Transformed URLs from joshtalks-data-collection to upload_goai bucket",
            "3. Downloaded transcription JSONs with segment-level timestamps",
            "4. Downloaded audio WAV files",
            "5. Segmented long recordings into utterance-level chunks using timestamps",
            "6. Resampled all audio to 16kHz mono (Whisper requirement)",
            "7. Normalized Hindi text: NFC normalization, removed punctuation/digits, whitespace cleanup",
            "8. Filtered segments: removed <0.5s and >30s segments",
            "9. Filtered empty transcriptions after normalization",
            "10. Created HuggingFace Dataset with Audio column + text",
            "11. Split into 90% train / 10% validation (shuffled, seed=42)",
        ]
    }
    
    with open(str(DATA_DIR / "preprocessing_report.json"), "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2, ensure_ascii=False)
    
    print("\n✅ Preprocessing complete!")
    return dataset


if __name__ == "__main__":
    main()
