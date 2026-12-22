import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
import itertools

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
    move = int(np.argmax(probs))
    return move

def check_win(board, player):
    for i in range(19):
        for j in range(19):
            if board[i][j] != player: continue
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
            return player
    return 0

# 모델 로드
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
epochs = [20, 21, 22, 23, 24]
models = {}
for e in epochs:
    m = OmokNet().to(device)
    m.load_state_dict(torch.load(f"omok_model_epoch_{e}.pth", map_location=device))
    m.eval()
    models[e] = m

# 토너먼트 진행
results = {e: {target: 0 for target in epochs if target != e} for e in epochs}
num_games = 3

print(f"Starting tournament: {epochs} models, {num_games} games per pair...")

for e1, e2 in itertools.permutations(epochs, 2):
    print(f"Match: Model {e1} (Black) vs Model {e2} (White)")
    wins_e1 = 0
    for _ in range(num_games):
        winner = play_game(models[e1], models[e2], device)
        if winner == 1: wins_e1 += 1
    results[e1][e2] = wins_e1
    print(f"Result: Model {e1} wins {wins_e1} out of {num_games}")

print("\n--- Tournament Results (Wins as Black) ---")
print("    " + " ".join([f"{e:>4}" for e in epochs]))
for e1 in epochs:
    row = f"{e1:>3} "
    for e2 in epochs:
        if e1 == e2: row += "   - "
        else: row += f"{results[e1][e2]:>4} "
    print(row)
