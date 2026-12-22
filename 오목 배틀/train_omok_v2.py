import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, Dataset
import numpy as np
import torch.nn.functional as F
import random
import os

# 1. 모델 아키텍처 (Residual Block 기반)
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

# 2. 커스텀 데이터셋 클래스 (라벨 포함)
class OmokDataset(Dataset):
    def __init__(self, file_path, augment=True):
        data = np.load(file_path)
        self.X = data['x']
        self.Y = data['y']
        self.P = data['p']
        self.V = data['v']
        self.augment = augment

    def __len__(self):
        return len(self.X)

    def __getitem__(self, idx):
        board = self.X[idx].astype(np.float32)
        move_idx = int(self.Y[idx])
        player = self.P[idx]
        value = self.V[idx].astype(np.float32)
        move_x, move_y = move_idx // 19, move_idx % 19
        
        if self.augment:
            k = random.randint(0, 3)
            board = np.rot90(board, k)
            for _ in range(k):
                move_x, move_y = move_y, 18 - move_x
            if random.random() > 0.5:
                board = np.fliplr(board)
                move_y = 18 - move_y
        
        input_tensor = np.zeros((3, 19, 19), dtype=np.float32)
        opp_player = 3 - player
        input_tensor[0][board == player] = 1.0
        input_tensor[1][board == opp_player] = 1.0
        input_tensor[2][:] = 1.0
        new_move_idx = move_x * 19 + move_y
        return torch.tensor(input_tensor), torch.tensor(new_move_idx, dtype=torch.long), torch.tensor(value, dtype=torch.float)

# 3. 추가 학습 함수
def train_omok_extended():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    batch_size = 256
    end_epoch = 25 # Train a bit further
    learning_rate = 0.0005

    print(f"Using device: {device}")

    try:
        dataset = OmokDataset('omok_dataset_combined.npz', augment=True)
        train_loader = DataLoader(dataset, batch_size=batch_size, shuffle=True, num_workers=2)
    except FileNotFoundError:
        print("Error: 'omok_dataset_labeled.npz' 파일을 찾을 수 없습니다.")
        return

    model = OmokNet(num_res_blocks=10).to(device)
    
    # Load epoch 24 if exists
    load_path = 'omok_model_epoch_24.pth'
    if os.path.exists(load_path):
        print(f"Loading weights from {load_path}...")
        model.load_state_dict(torch.load(load_path, map_location=device))
        start_epoch = 25
    else:
        start_epoch = 1

    optimizer = optim.Adam(model.parameters(), lr=learning_rate)
    criterion_policy = nn.CrossEntropyLoss()
    criterion_value = nn.MSELoss()
    
    model.train()
    for epoch in range(start_epoch, end_epoch + 1):
        total_policy_loss = 0
        total_value_loss = 0
        
        for batch_idx, (inputs, targets, values) in enumerate(train_loader):
            inputs, targets, values = inputs.to(device), targets.to(device), values.to(device)
            optimizer.zero_grad()
            policy_out, value_out = model(inputs)
            
            p_loss = criterion_policy(policy_out, targets)
            v_loss = criterion_value(value_out.view(-1), values)
            
            loss = p_loss + v_loss
            loss.backward()
            optimizer.step()
            
            total_policy_loss += p_loss.item()
            total_value_loss += v_loss.item()
            
            if batch_idx % 100 == 0:
                print(f'Epoch: {epoch}/{end_epoch} | Batch: {batch_idx}/{len(train_loader)} | P-Loss: {p_loss.item():.4f} | V-Loss: {v_loss.item():.4f}')

        print(f'==> Epoch {epoch} Complete | Avg P-Loss: {total_policy_loss/len(train_loader):.4f} | Avg V-Loss: {total_value_loss/len(train_loader):.4f}')
        torch.save(model.state_dict(), f'omok_model_epoch_{epoch}.pth')

if __name__ == "__main__":
    train_omok_extended()
