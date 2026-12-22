import numpy as np
import torch
import os
from battle_models import OmokNet, play_game, check_win, get_action
from mcts import MCTS

# Self-Play Settings
NUM_GAMES = 100 # Generating 100 games per run
MODEL_PATH = "omok_model_epoch_25.pth"
OUTPUT_FILE = "selfplay_data.npz"

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model = OmokNet().to(device)
model.load_state_dict(torch.load(MODEL_PATH, map_location=device))
model.eval()

# Structure to store data
# X: board states (N, 19, 19)
# Y: moves (N)
# P: player (N)
# V: value (N)
states = []
moves = []
players = []
values = []

def generate_selfplay(num_games):
    for game_idx in range(num_games):
        board = np.zeros((19, 19), dtype=np.int8)
        game_history = []
        winner = 0
        
        for turn in range(19 * 19):
            player = 1 if turn % 2 == 0 else 2
            
            # Using MCTS for move selection
            # Note: We need a faster simulation for bulk data generation
            mcts = MCTS(model, device, num_simulations=10) 
            action = mcts.run(board, player)
            
            if action is None:
                break
                
            x, y = action // 19, action % 19
            
            # Store state for training
            # We need to replicate the input format used in training
            state = board.copy()
            states.append(state)
            moves.append(action)
            players.append(player)
            game_history.append((len(states) - 1, player))
            
            board[x, y] = player
            
            if check_win(board, x, y, player):
                winner = player
                break
        
        # Backpropagate winner to the game history
        for idx, p in game_history:
            if winner == 0:
                values.append(0.0) # Draw
            elif p == winner:
                values.append(1.0) # Win
            else:
                values.append(-1.0) # Loss
        
        if (game_idx + 1) % 10 == 0:
            print(f"Generated {game_idx + 1}/{num_games} games...")

    return np.array(states), np.array(moves), np.array(players), np.array(values)

print(f"Starting self-play to generate data using {MODEL_PATH}...")
X, Y, P, V = generate_selfplay(NUM_GAMES)

# Save
if os.path.exists(OUTPUT_FILE):
    old_data = np.load(OUTPUT_FILE)
    X = np.concatenate([old_data['x'], X])
    Y = np.concatenate([old_data['y'], Y])
    P = np.concatenate([old_data['p'], P])
    V = np.concatenate([old_data['v'], V])

np.savez(OUTPUT_FILE, x=X, y=Y, p=P, v=V)
print(f"Saved {len(X)} samples to {OUTPUT_FILE}")
