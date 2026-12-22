import socket
import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np

# --- Model Definition (Must match training exactly) ---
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

# Load model
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("모델을 불러오는 중입니다... 잠시만 기다려 주세요.", flush=True)
model = OmokNet().to(device)
model.load_state_dict(torch.load("omok_model_epoch_24.pth", map_location=device))
model.eval()
print("모델 로딩 완료!", flush=True)

# Socket Server
HOST = '127.0.0.1'
PORT = 65432
server = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
server.bind((HOST, PORT))
server.listen(5)
print(f"AI Inference Server listening on {HOST}:{PORT}...")

while True:
    conn, addr = server.accept()
    try:
        data = conn.recv(361 + 1)
        if len(data) < 362: continue
        
        board = np.frombuffer(data[:361], dtype=np.int8).reshape(19, 19)
        player = data[361]
        
        # Preprocess
        input_tensor = np.zeros((1, 3, 19, 19), dtype=np.float32)
        opp_player = 3 - player
        input_tensor[0, 0][board == player] = 1.0
        input_tensor[0, 1][board == opp_player] = 1.0
        input_tensor[0, 2][:] = 1.0
        
        with torch.no_grad():
            policy, _ = model(torch.tensor(input_tensor).to(device))
            probs = F.softmax(policy, dim=1).cpu().numpy()[0]
        
        # Mask invalid
        probs = probs * (board.flatten() == 0)
        move = int(np.argmax(probs))
        
        conn.sendall(move.to_bytes(2, byteorder='little'))
    finally:
        conn.close()
