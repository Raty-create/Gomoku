import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, Dataset
import numpy as np
import torch.nn.functional as F
import random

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

# 2. 커스텀 데이터셋 클래스 (실시간 증강 및 텐서 변환)
class OmokDataset(Dataset):
    def __init__(self, file_path, augment=True):
        data = np.load(file_path)
        self.X = data['x'] # (N, 19, 19) int8
        self.Y = data['y'] # (N,) int16
        self.P = data['p'] # (N,) int8
        self.augment = augment

    def __len__(self):
        return len(self.X)

    def __getitem__(self, idx):
        board = self.X[idx].astype(np.float32)
        move_idx = int(self.Y[idx])
        player = self.P[idx]
        
        move_x, move_y = move_idx // 19, move_idx % 19
        
        # 증강 (Augmentation) 적용
        if self.augment:
            # 90도 회전 (0, 1, 2, 3번)
            k = random.randint(0, 3)
            board = np.rot90(board, k)
            
            # 좌표 변환
            for _ in range(k):
                move_x, move_y = move_y, 18 - move_x
                
            # 좌우 대칭
            if random.random() > 0.5:
                board = np.fliplr(board)
                move_y = 18 - move_y
        
        # 3채널 입력 텐서 생성
        # Ch0: 현재 플레이어의 돌, Ch1: 상대 플레이어의 돌, Ch2: 현재 플레이어 표시(전체 1)
        input_tensor = np.zeros((3, 19, 19), dtype=np.float32)
        opp_player = 3 - player
        
        input_tensor[0][board == player] = 1.0
        input_tensor[1][board == opp_player] = 1.0
        input_tensor[2][:] = 1.0
        
        new_move_idx = move_x * 19 + move_y
        
        return torch.tensor(input_tensor), torch.tensor(new_move_idx, dtype=torch.long)

# 3. 학습 함수
def train_omok():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    batch_size = 256
    epochs = 10
    learning_rate = 0.001

    print(f"Using device: {device}")

    try:
        dataset = OmokDataset('omok_dataset.npz', augment=True)
        train_loader = DataLoader(dataset, batch_size=batch_size, shuffle=True, num_workers=2)
    except FileNotFoundError:
        print("Error: 'omok_dataset.npz' 파일을 찾을 수 없습니다.")
        return

    model = OmokNet(num_res_blocks=10).to(device)
    optimizer = optim.Adam(model.parameters(), lr=learning_rate)
    criterion_policy = nn.CrossEntropyLoss()
    
    model.train()
    for epoch in range(epochs):
        total_loss = 0
        correct = 0
        total = 0
        
        for batch_idx, (inputs, targets) in enumerate(train_loader):
            inputs, targets = inputs.to(device), targets.to(device)
            
            optimizer.zero_grad()
            policy_out, _ = model(inputs)
            
            loss = criterion_policy(policy_out, targets)
            loss.backward()
            optimizer.step()
            
            total_loss += loss.item()
            _, predicted = policy_out.max(1)
            total += targets.size(0)
            correct += predicted.eq(targets).sum().item()
            
            if batch_idx % 100 == 0:
                print(f'Epoch: {epoch+1}/{epochs} | Batch: {batch_idx}/{len(train_loader)} | Loss: {loss.item():.4f} | Acc: {100.*correct/total:.2f}%')

        print(f'==> Epoch {epoch+1} Complete | Avg Loss: {total_loss/len(train_loader):.4f} | Acc: {100.*correct/total:.2f}%')
        torch.save(model.state_dict(), f'omok_model_epoch_{epoch+1}.pth')

if __name__ == "__main__":
    train_omok()
