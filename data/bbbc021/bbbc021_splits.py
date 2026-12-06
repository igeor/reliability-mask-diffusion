import os
import sys
sys.path.append(os.path.join(os.path.dirname('./'), '..'))

import numpy as np
import pandas as pd
import argparse

# Parse command line arguments
parser = argparse.ArgumentParser(description='Create train/test splits for BBBC021 dataset')
parser.add_argument('--metadata', type=str, default='metadata.csv', 
                    help='Path to metadata CSV file containing file_name column')
parser.add_argument('--output', type=str, default='metadata_with_splits.csv',
                    help='Output CSV file path with split columns')
parser.add_argument('--seed', type=int, default=42,
                    help='Random seed for reproducibility')
args = parser.parse_args()

# Set random seed for reproducibility
np.random.seed(args.seed)
rng = np.random.default_rng(args.seed)

# Load metadata
print(f"Loading metadata from: {args.metadata}")
if not os.path.exists(args.metadata):
    raise FileNotFoundError(f"Metadata file not found: {args.metadata}")

metadata_df = pd.read_csv(args.metadata)

# Check if file_name column exists
if 'file_name' not in metadata_df.columns:
    raise KeyError("Column 'file_name' not found in metadata CSV.")

print(f"Loaded {len(metadata_df)} samples from metadata")

# Get total number of samples
N = len(metadata_df)

# Define split percentages and ratios
splits = {
    'split_50': 0.50,
    'split_30': 0.30,
    'split_10': 0.10
}

# Generate random indices for shuffling
shuffled_indices = np.arange(N)
rng.shuffle(shuffled_indices)

# Initialize columns for each split
for split_name in splits.keys():
    metadata_df[split_name] = False  # Initialize with 0 (test)

# Create splits and assign train/test labels
start_idx = 0
for split_name, ratio in splits.items():
    split_size = int(N * ratio)
    train_indices = shuffled_indices[start_idx:start_idx + split_size]
    
    # Assign 1 (True) for train, 0 (False) for test
    metadata_df.loc[train_indices, split_name] = True
    
    print(f"Split '{split_name}' ({int(ratio*100)}%): "
          f"{split_size} train samples, {N - split_size} test samples")
    
    start_idx += split_size

# Save the output
output_dir = os.path.dirname(args.output)
if output_dir and not os.path.exists(output_dir):
    os.makedirs(output_dir, exist_ok=True)

metadata_df.to_csv(args.output, index=False)
print(f"\nSaved splits to: {args.output}")
print(f"Columns in output: {list(metadata_df.columns)}")
