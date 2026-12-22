import numpy as np
import torch
from battle_models import OmokNet, check_win

# Load existing data
data = np.load('omok_dataset.npz')
X = data['x']
# Assuming X are board states in some representation, need to reconstruct full board
# Let's assume they are already (19, 19) boards
num_samples = len(X)
winners = np.zeros(num_samples, dtype=np.float32)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model = OmokNet().to(device)
# Use a trained model to simulate outcomes
model.load_state_dict(torch.load("omok_model_epoch_20.pth", map_location=device))
model.eval()

def simulate_from_state(board, player):
    # Very simple rollout to determine winner
    curr_board = board.copy()
    curr_player = player
    for _ in range(100): # Limit depth
        # Pick random legal move
        legal_moves = np.argwhere(curr_board == 0)
        if len(legal_moves) == 0:
            return 0 # Draw
        move = legal_moves[np.random.choice(len(legal_moves))]
        x, y = move
        curr_board[x, y] = curr_player
        if check_win(curr_board, x, y, curr_player):
            return curr_player
        curr_player = 3 - curr_player
    return 0

print(f"Labeling {num_samples} samples...")
for i in range(num_samples):
    board = X[i]
    player = data['p'][i]
    winner = simulate_from_state(board, player)
    if winner == player:
        winners[i] = 1.0
    elif winner == 0:
        winners[i] = 0.0
    else:
        winners[i] = -1.0
    if i % 1000 == 0:
        print(f"Processed {i}/{num_samples}")

np.savez('omok_dataset_labeled.npz', x=data['x'], y=data['y'], p=data['p'], v=winners)
print("Finished labeling. Saved to 'omok_dataset_labeled.npz'")
