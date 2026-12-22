import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
import random

# 모델 정의 (inference_server와 동일)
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
        self.start_conv = nn.Sequential(nn.Conv2d(3, 128, kernel_size=3, padding=1), nn.BatchNorm2d(128), nn.ReLU())
        self.res_blocks = nn.ModuleList([ResidualBlock(128, 128) for _ in range(num_res_blocks)])
        self.policy_head = nn.Sequential(nn.Conv2d(128, 2, kernel_size=1), nn.BatchNorm2d(2), nn.ReLU(), nn.Flatten(), nn.Linear(2 * 19 * 19, 19 * 19))
        self.value_head = nn.Sequential(nn.Conv2d(128, 1, kernel_size=1), nn.BatchNorm2d(1), nn.ReLU(), nn.Flatten(), nn.Linear(19 * 19, 128), nn.ReLU(), nn.Linear(128, 1), nn.Tanh())
    def forward(self, x):
        x = self.start_conv(x)
        for block in self.res_blocks:
            x = block(x)
        policy = self.policy_head(x)
        value = self.value_head(x)
        return policy, value

def get_move(model, board, player, device):
    input_tensor = np.zeros((1, 3, 19, 19), dtype=np.float32)
    opp_player = 3 - player
    input_tensor[0, 0][board == player] = 1.0
    input_tensor[0, 1][board == opp_player] = 1.0
    input_tensor[0, 2][:] = 1.0
    
    with torch.no_grad():
        policy, _ = model(torch.tensor(input_tensor).to(device))
        probs = F.softmax(policy, dim=1).cpu().numpy()[0]
    
    probs = probs * (board.flatten() == 0)
    # 선택 전략: 확률이 가장 높은 곳 (Greedy)
    move = int(np.argmax(probs))
    return move

def check_win(board, player):
    # 간단한 오목 승리 조건 체크 (19x19)
    for i in range(19):
        for j in range(19):
            if board[i][j] != player: continue
            # 가로, 세로, 대각선, 역대각선
            for dx, dy in [(0, 1), (1, 0), (1, 1), (1, -1)]:
                count = 0
                for k in range(5):
                    ni, nj = i + dx * k, j + dy * k
                    if 0 <= ni < 19 and 0 <= nj < 19 and board[ni][nj] == player:
                        count += 1
                    else: break
                if count == 5: return True
    return False

def play_game(model1, model2, device):
    board = np.zeros((19, 19), dtype=np.int8)
    for turn in range(19 * 19):
        player = (turn % 2) + 1
        model = model1 if player == 1 else model2
        
        move = get_move(model, board, player, device)
        board[move // 19][move % 19] = player
        
        if check_win(board, player):
            return player # Winner
    return 0 # Draw

# 모델 로드
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model24 = OmokNet().to(device)
model24.load_state_dict(torch.load("omok_model_epoch_24.pth", map_location=device))
model24.eval()

model25 = OmokNet().to(device)
model25.load_state_dict(torch.load("omok_model_epoch_25.pth", map_location=device))
model25.eval()

# 대국 진행
wins = {1: 0, 2: 0, 0: 0}
num_games = 10
print(f"Starting {num_games} games: Model24(Black) vs Model25(White)...")

for i in range(num_games):
    winner = play_game(model24, model25, device)
    wins[winner] += 1
    print(f"Game {i+1}: Winner = {'Model24' if winner==1 else 'Model25' if winner==2 else 'Draw'}")

print(f"Results: Model24 wins {wins[1]}, Model25 wins {wins[2]}, Draws {wins[0]}")
