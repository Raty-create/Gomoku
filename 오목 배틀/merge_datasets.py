import numpy as np
import os

# Load original dataset
original_data = np.load('omok_dataset_labeled.npz')
# Load self-play data
selfplay_data = np.load('selfplay_data.npz')

# Merge
X = np.concatenate([original_data['x'], selfplay_data['x']])
Y = np.concatenate([original_data['y'], selfplay_data['y']])
P = np.concatenate([original_data['p'], selfplay_data['p']])
V = np.concatenate([original_data['v'], selfplay_data['v']])

# Save
np.savez('omok_dataset_combined.npz', x=X, y=Y, p=P, v=V)
print(f"Successfully merged datasets. Total samples: {len(X)}")
