import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
import random
from mcts import MCTS

# --- Model Definition (Must match training) ---
class ResidualBlock(nn.Module):
    def __init__(self, in_channels, out_channels):
        super(ResidualBlock, self).__init__()
        self.conv1 = nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1)
        self.bn1 = nn.BatchNorm2d(out_channels)
        self.conv2 = nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1)
        self.bn2 = nn.BatchNorm2d(out_channels)

    def forward(self, x):
        residual = x
        out = F.relu(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        out += residual
        return F.relu(out)

class OmokNet(nn.Module):
    def __init__(self, num_res_blocks=10):
        super(OmokNet, self).__init__()
        self.start_conv = nn.Sequential(
            nn.Conv2d(3, 128, kernel_size=3, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU()
        )
        self.res_blocks = nn.ModuleList([ResidualBlock(128, 128) for _ in range(num_res_blocks)])
        self.policy_head = nn.Sequential(
            nn.Conv2d(128, 2, kernel_size=1),
            nn.BatchNorm2d(2),
            nn.ReLU(),
            nn.Flatten(),
            nn.Linear(2 * 19 * 19, 19 * 19)
        )
        self.value_head = nn.Sequential(
            nn.Conv2d(128, 1, kernel_size=1),
            nn.BatchNorm2d(1),
            nn.ReLU(),
            nn.Flatten(),
            nn.Linear(19 * 19, 128),
            nn.ReLU(),
            nn.Linear(128, 1),
            nn.Tanh()
        )

    def forward(self, x):
        x = self.start_conv(x)
        for block in self.res_blocks:
            x = block(x)
        policy = self.policy_head(x)
        value = self.value_head(x)
        return policy, value

# --- Game Logic ---
def check_win(board, x, y, player):
    directions = [(1,0), (0,1), (1,1), (1,-1)]
    for dx, dy in directions:
        count = 1
        # Positive direction
        nx, ny = x + dx, y + dy
        while 0 <= nx < 19 and 0 <= ny < 19 and board[nx, ny] == player:
            count += 1
            nx += dx
            ny += dy
        # Negative direction
        nx, ny = x - dx, y - dy
        while 0 <= nx < 19 and 0 <= ny < 19 and board[nx, ny] == player:
            count += 1
            nx -= dx
            ny -= dy
        if count >= 5:
            return True
    return False

def get_action(model, board, player, device, temperature=0.5):
    # Using MCTS for smarter move selection
    mcts = MCTS(model, device, num_simulations=20)
    action = mcts.run(board, player)
    return action

def play_game(model_black, model_white, device):
    board = np.zeros((19, 19), dtype=np.int8)
    for turn in range(19 * 19):
        player = 1 if turn % 2 == 0 else 2
        model = model_black if player == 1 else model_white
        
        action = get_action(model, board, player, device)
        if action is None:
            return 0 # Draw
        
        x, y = action // 19, action % 19
        board[x, y] = player
        
        if check_win(board, x, y, player):
            return player
    return 0

# --- Main Battle Loop ---
def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Battle starting on {device}...")
    
    # Load Baseline (20) and Improved (25)
    m20 = OmokNet().to(device)
    m20.load_state_dict(torch.load("omok_model_epoch_20.pth", map_location=device))
    m20.eval()
    
    m25 = OmokNet().to(device)
    m25.load_state_dict(torch.load("omok_model_epoch_25.pth", map_location=device))
    m25.eval()
    
    num_games = 1 # Running very few games for fast evaluation
    m20_wins = 0
    m25_wins = 0
    draws = 0
    
    print(f"Playing {num_games * 2} games (1 as Black, 1 as White)...")
    
    # m20 as Black, m25 as White
    for i in range(num_games):
        res = play_game(m20, m25, device)
        if res == 1: m20_wins += 1
        elif res == 2: m25_wins += 1
        else: draws += 1
        
    # m25 as Black, m20 as White
    for i in range(num_games):
        res = play_game(m25, m20, device)
        if res == 1: m25_wins += 1
        elif res == 2: m20_wins += 1
        else: draws += 1
        
    print("\n" + "="*30)
    print(f"BATTLE RESULT (20 vs 25)")
    print(f"Epoch 20 Wins: {m20_wins}")
    print(f"Epoch 25 Wins: {m25_wins}")
    print(f"Draws: {draws}")
    print("="*30)

if __name__ == "__main__":
    main()
