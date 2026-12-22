import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset
import numpy as np
import torch.nn.functional as F
import os
import random

# Model Definition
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

class OmokDataset(Dataset):
    def __init__(self, file_path, augment=False):
        data = np.load(file_path)
        self.X = data['x']
        self.Y = data['y']
        self.P = data['p']
        self.augment = augment

    def __len__(self):
        return len(self.X)

    def __getitem__(self, idx):
        board = self.X[idx].astype(np.float32)
        move_idx = int(self.Y[idx])
        player = self.P[idx]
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
        return torch.tensor(input_tensor), torch.tensor(new_move_idx, dtype=torch.long)

def evaluate_models():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")
    
    # Load dataset
    try:
        dataset = OmokDataset('omok_dataset.npz', augment=False)
        print(f"Dataset loaded. Total samples: {len(dataset)}")
    except FileNotFoundError:
        print("Error: 'omok_dataset.npz' not found.")
        return

    # Use a fixed subset of 10,000 samples for evaluation (reproducible)
    indices = list(range(len(dataset)))
    random.seed(42)
    random.shuffle(indices)
    eval_indices = indices[:10000]
    
    eval_subset = torch.utils.data.Subset(dataset, eval_indices)
    eval_loader = DataLoader(eval_subset, batch_size=256, shuffle=False, num_workers=0)
    
    criterion = nn.CrossEntropyLoss()
    
    epochs_found = []
    for i in range(1, 21):
        filename = f"omok_model_epoch_{i}.pth"
        if os.path.exists(filename):
            epochs_found.append(i)
            
    print(f"Found checkpoints for epochs: {epochs_found}")
    
    print("-" * 50)
    print(f"{'Epoch':<10}{'Loss':<15}{'Accuracy':<15}")
    print("-" * 50)
    
    for epoch in epochs_found:
        model = OmokNet(num_res_blocks=10).to(device)
        try:
            model.load_state_dict(torch.load(f"omok_model_epoch_{epoch}.pth", map_location=device))
            model.eval()
            
            total_loss = 0.0
            correct = 0
            total = 0
            
            with torch.no_grad():
                for inputs, targets in eval_loader:
                    inputs, targets = inputs.to(device), targets.to(device)
                    policy_out, _ = model(inputs)
                    loss = criterion(policy_out, targets)
                    
                    total_loss += loss.item() * inputs.size(0)
                    _, predicted = policy_out.max(1)
                    total += targets.size(0)
                    correct += predicted.eq(targets).sum().item()
                    
            avg_loss = total_loss / total
            accuracy = 100.0 * correct / total
            print(f"Epoch {epoch:<5}: Loss = {avg_loss:.4f} | Accuracy = {accuracy:.2f}%")
        except Exception as e:
            print(f"Error evaluating epoch {epoch}: {e}")

if __name__ == "__main__":
    evaluate_models()
