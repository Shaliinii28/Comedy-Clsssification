import pandas as pd
import subprocess
import os
import time
import cv2
import numpy as np
from PIL import Image
import torch
import re
try:
    import clip
except ImportError as e:
    print(f"Failed to import CLIP: {str(e)}. Please install it using: pip install git+https://github.com/openai/CLIP.git")
    exit(1)
from pathlib import Path

# Configuration
VIDEO_DIR = '/content/videos/'
PREPROCESSED_DIR = '/content/preprocessed_videos/'
FEATURES_DIR = '/content/features/'
TRAIN_FEATURES_DIR = f"{FEATURES_DIR}/train/"
TEST_FEATURES_DIR = f"{FEATURES_DIR}/test/"
FAILED_LOG_FILE = '/content/features/failed_processing.txt'
PROCESSED_LOG_FILE = '/content/features/processed_videos.csv'
TRAIN_FEATURES_FILE = '/content/features/train_features.npy'
TRAIN_LABELS_FILE = '/content/features/train_labels.npy'
TRAIN_METADATA_FILE = '/content/features/train_metadata.csv'
TEST_FEATURES_FILE = '/content/features/test_features.npy'
TEST_LABELS_FILE = '/content/features/test_labels.npy'
TEST_METADATA_FILE = '/content/features/test_metadata.csv'
NUM_FRAMES = 16  # Frames to sample for MovieCLIP
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

# Create directories
os.makedirs(PREPROCESSED_DIR, exist_ok=True)
os.makedirs(TRAIN_FEATURES_DIR, exist_ok=True)
os.makedirs(TEST_FEATURES_DIR, exist_ok=True)

# Initialize log files
if not os.path.exists(FAILED_LOG_FILE):
    with open(FAILED_LOG_FILE, 'w') as f:
        f.write("Failed Processing:\n")
if not os.path.exists(PROCESSED_DIR):
    with open(PROCESSED_LOG_FILE, 'w') as f:
        f.write("video_id\n")

# Function to extract video_id from YouTube link
def extract_video_id(url):
    try:
        # Match YouTube URL patterns (e.g., youtube.com/watch?v=abc123, youtu.be/abc123)
        pattern = r'(?:v=|youtu\.be/)([a-zA-Z0-9_-]{11})'
        match = re.search(pattern, url)
        if match:
            return match.group(1)
        else:
            raise ValueError(f"Invalid YouTube URL: {url}")
    except Exception as e:
        print(f"Error extracting video_id from {url}: {str(e)}")
        return None

# Load processed video IDs
processed_videos = set()
if os.path.exists(PROCESSED_LOG_FILE):
    with open(PROCESSED_LOG_FILE, 'r') as f:
        lines = f.readlines()[1:]  # Skip header
        processed_videos = {line.strip() for line in lines}

# Load existing features, labels, and metadata
def load_existing_data(features_file, labels_file, metadata_file):
    features_list = []
    labels_list = []
    metadata_list = []
    if os.path.exists(features_file) and os.path.exists(labels_file) and os.path.exists(metadata_file):
        features_list = list(np.load(features_file, allow_pickle=True))
        labels_list = list(np.load(labels_file, allow_pickle=True))
        metadata_list = pd.read_csv(metadata_file).to_dict('records')
    return features_list, labels_list, metadata_list

train_features_list, train_labels_list, train_metadata_list = load_existing_data(
    TRAIN_FEATURES_FILE, TRAIN_LABELS_FILE, TRAIN_METADATA_FILE
)
test_features_list, test_labels_list, test_metadata_list = load_existing_data(
    TEST_FEATURES_FILE, TEST_LABELS_FILE, TEST_METADATA_FILE
)

# Load MovieCLIP model
try:
    # Verify CLIP installation
    print("Available CLIP models:", clip.available_models())
    if 'ViT-B/32' not in clip.available_models():
        raise ValueError("ViT-B/32 model not available in CLIP. Check installation.")
    clip_model, preprocess = clip.load("ViT-B/32", device=DEVICE, jit=False)
    print("CLIP ViT-B/32 model loaded successfully!")
    
    # Load MovieCLIP weights (assumes fine-tuned CLIP model)
    movieclip_weights_path = Path("pretrained_models/movieclip_model.pth")
    if os.path.exists(movieclip_weights_path):
        movieclip_state_dict = torch.load(movieclip_weights_path, map_location=DEVICE)
        clip_model.load_state_dict(movieclip_state_dict, strict=False)
        print("MovieCLIP weights loaded successfully!")
    else:
        print(f"Warning: {movieclip_weights_path} not found. Using base CLIP ViT-B/32 model.")
    
    movieclip_model = clip_model
    movieclip_model.eval()
except Exception as e:
    print(f"Failed to load MovieCLIP model: {str(e)}")
    with open(FAILED_LOG_FILE, 'a') as f:
        f.write(f"Model Loading Error: {str(e)}\n")
    exit(1)

# Function to preprocess video
def preprocess_video(input_path, output_path):
    try:
        cmd = [
            'ffmpeg', '-i', input_path, '-vf', 'scale=224:224', '-r', '30',
            '-c:v', 'libx264', '-c:a', 'aac', output_path
        ]
        subprocess.run(cmd, check=True, capture_output=True, text=True)
        return True
    except subprocess.CalledProcessError as e:
        print(f"Preprocessing failed for {input_path}: {e.stderr}")
        return False

# Function to extract frames
def extract_frames(video_path, num_frames=NUM_FRAMES):
    cap = cv2.VideoCapture(video_path)
    frames = []
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    if total_frames < num_frames:
        print(f"Video {video_path} has fewer than {num_frames} frames.")
        return []
    step = max(1, total_frames // num_frames)
    for i in range(0, total_frames, step):
        cap.set(cv2.CAP_PROP_POS_FRAMES, i)
        ret, frame = cap.read()
        if ret:
            frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            frame = Image.fromarray(frame)
            frames.append(frame)
        if len(frames) >= num_frames:
            break
    cap.release()
    return frames

# Function to process videos
def process_videos(csv_path, features_dir, features_file, labels_file, metadata_file, is_test=False):
    df = pd.read_csv(csv_path)
    features_list, labels_list, metadata_list = load_existing_data(features_file, labels_file, metadata_file)

    # Handle test CSV with only youtube_link
    if is_test:
        if 'youtube_link' not in df.columns:
            raise ValueError("Test CSV must contain 'youtube_link' column")
        # Derive video_id from youtube_link
        df['video_id'] = df['youtube_link'].apply(extract_video_id)
        # Add default columns
        df['title'] = "Unknown"
        df['duration'] = -1
        df['label1'] = "Unknown"
        df['is_comedy'] = -1
    else:
        # Verify training CSV columns
        required_columns = ['video_id', 'youtube_link', 'title', 'duration', 'label1', 'is_comedy']
        if not all(col in df.columns for col in required_columns):
            raise ValueError(f"Training CSV must contain columns: {required_columns}")

    for index, row in df.iterrows():
        video_id = row['video_id']
        if video_id in processed_videos:
            print(f"Video {video_id} already processed. Skipping.")
            continue

        if video_id is None:
            print(f"Skipping invalid video_id for URL: {row['youtube_link']}")
            with open(FAILED_LOG_FILE, 'a') as f:
                f.write(f"Invalid video_id: {row['youtube_link']}\n")
            continue

        original_path = f"{VIDEO_DIR}/{video_id}.mp4"
        preprocessed_path = f"{PREPROCESSED_DIR}/{video_id}_preprocessed.mp4"
        feature_path = f"{features_dir}/{video_id}_feature.npy"

        # Check if video exists
        if not os.path.exists(original_path):
            print(f"Video {video_id} not found at {original_path}. Skipping.")
            with open(FAILED_LOG_FILE, 'a') as f:
                f.write(f"{video_id}: Video file missing\n")
            continue

        # Step 1: Preprocess video (skip if preprocessed file exists)
        if not os.path.exists(preprocessed_path):
            if not preprocess_video(original_path, preprocessed_path):
                with open(FAILED_LOG_FILE, 'a') as f:
                    f.write(f"{video_id}: Preprocessing failed\n")
                time.sleep(1.0)
                continue
        else:
            print(f"Preprocessed video {video_id} already exists. Skipping preprocessing.")

        # Step 2: Extract features
        try:
            frames = extract_frames(preprocessed_path, num_frames=NUM_FRAMES)
            if not frames:
                print(f"Skipping feature extraction for video {video_id} due to insufficient frames.")
                with open(FAILED_LOG_FILE, 'a') as f:
                    f.write(f"{video_id}: Insufficient frames\n")
                time.sleep(1.0)
                continue

            preprocessed_frames = torch.stack([preprocess(frame) for frame in frames]).to(DEVICE)
            with torch.no_grad():
                features = movieclip_model.encode_image(preprocessed_frames)
                video_feature = features.mean(dim=0).cpu().numpy()

            np.save(feature_path, video_feature)
            features_list.append(video_feature)
            label = row['is_comedy']
            labels_list.append(1 if label == 1 else 0 if not is_test else -1)
            metadata_list.append({
                'video_id': video_id,
                'youtube_link': row['youtube_link'],
                'title': row['title'],
                'duration': row['duration'],
                'label1': row['label1'],
                'is_comedy': label
            })
            print(f"Extracted features for video {video_id}")

            # Log processed video
            with open(PROCESSED_LOG_FILE, 'a') as f:
                f.write(f"{video_id}\n")
            processed_videos.add(video_id)

        except Exception as e:
            print(f"Feature extraction failed for video {video_id}: {str(e)}")
            with open(FAILED_LOG_FILE, 'a') as f:
                f.write(f"{video_id}: Feature extraction failed - {str(e)}\n")

        # Step 3: Save periodically
        if (index + 1) % 100 == 0 or (index + 1) == len(df):
            np.save(features_file, np.array(features_list, dtype=object))
            np.save(labels_file, np.array(labels_list, dtype=object))
            pd.DataFrame(metadata_list).to_csv(metadata_file, index=False)
            print(f"Saved features, labels, and metadata after {index + 1} videos")

        # Short pause to avoid I/O issues
        time.sleep(1.0)

    return features_list, labels_list, metadata_list

# Main execution
if __name__ == "__main__":
    # Process training dataset
    print("Processing training dataset...")
    process_videos(
        csv_path='/content/deduplicated_videos.csv',
        features_dir=TRAIN_FEATURES_DIR,
        features_file=TRAIN_FEATURES_FILE,
        labels_file=TRAIN_LABELS_FILE,
        metadata_file=TRAIN_METADATA_FILE,
        is_test=False
    )

    # Process testing dataset
    print("Processing testing dataset...")
    process_videos(
        csv_path='/content/malayalam_test_videos.csv',
        features_dir=TEST_FEATURES_DIR,
        features_file=TEST_FEATURES_FILE,
        labels_file=TEST_LABELS_FILE,
        metadata_file=TEST_METADATA_FILE,
        is_test=True
    )

    print("Training phase complete!")