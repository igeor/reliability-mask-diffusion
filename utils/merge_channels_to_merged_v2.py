import os
import re
import tifffile
import numpy as np
import pandas as pd

# Directory containing the split channel images
input_dir = r'datasets/BBBC021/Week10_40111'
# Output directory for merged images
output_dir = r'datasets/BBBC021/Week10_40111_Merged_V2'
os.makedirs(output_dir, exist_ok=True)

# Regex to match alias and channel
pattern = re.compile(r'^(Week10_200907_[A-Z0-9]+_s[0-9]+)_w([124])')

# Map channel suffix to index (order: w1, w2, w4)
channel_order = {'w1': 0, 'w2': 1, 'w4': 2}

# Find all files and group by alias
files = [f for f in os.listdir(input_dir) if f.endswith('.tif')]
alias_dict = {}
for f in files:
    m = pattern.match(f)
    if m:
        alias = m.group(1)
        w = m.group(2)
        ch_key = f'w{w}'
        if alias not in alias_dict:
            alias_dict[alias] = {}
        alias_dict[alias][ch_key] = f

# Only keep aliases with all 3 channels
merged_filenames = []
for alias, ch_files in alias_dict.items():
    if all(k in ch_files for k in ['w1', 'w2', 'w4']):
        # Read and stack channels
        imgs = []
        for ch in ['w1', 'w2', 'w4']:
            img = tifffile.imread(os.path.join(input_dir, ch_files[ch]))
            imgs.append(img)
        arr = np.stack(imgs, axis=0)  # shape: (3, H, W)
        out_path = os.path.join(output_dir, f'{alias}.tif')
        tifffile.imwrite(out_path, arr)
        merged_filenames.append(f'{alias}.tif')

# Write metadata.csv
meta_df = pd.DataFrame({'file_name': merged_filenames})
meta_df.to_csv(os.path.join(output_dir, 'metadata.csv'), index=False)
print(f'Merged {len(merged_filenames)} images. Metadata written.')
