import os
import numpy as np

def parse_psq_file(file_path):
    """
    Gomocup .psq 파일을 파싱하여 수순(moves) 리스트를 반환합니다.
    """
    moves = []
    try:
        with open(file_path, 'r', encoding='utf-8', errors='ignore') as f:
            for line in f:
                line = line.strip()
                if not line or not line[0].isdigit():
                    continue
                parts = line.split(',')
                if len(parts) >= 2:
                    if parts[0].isdigit() and parts[1].isdigit():
                        x, y = int(parts[0]), int(parts[1])
                        moves.append((x, y))
    except Exception as e:
        print(f"Error parsing {file_path}: {e}")
    return moves

def process_directory(base_dir, output_file):
    """
    메모리 효율적인 방식으로 데이터를 전처리합니다.
    증강(Augmentation)은 학습 단계에서 실시간으로 수행하도록 변경합니다.
    """
    X = [] # 보드 상태 (int8)
    Y = [] # 다음 수 인덱스 (int64)
    P = [] # 현재 차례인 플레이어 (int8)
    
    psq_files = []
    for root, dirs, files in os.walk(base_dir):
        for file in files:
            if file.endswith('.psq'):
                psq_files.append(os.path.join(root, file))
    
    print(f"Found {len(psq_files)} files. Starting processing...")

    for i, file_path in enumerate(psq_files):
        if i % 1000 == 0:
            print(f"Processing file {i}/{len(psq_files)}...")
        
        moves = parse_psq_file(file_path)
        board = np.zeros((19, 19), dtype=np.int8)
        
        for move_num, (x, y) in enumerate(moves):
            if x >= 19 or y >= 19: continue
            
            # 현재 상태 저장 (수 놓기 전 보드)
            current_player = 1 if move_num % 2 == 0 else 2
            
            X.append(board.copy())
            Y.append(x * 19 + y)
            P.append(current_player)
            
            # 보드에 돌 놓기 (다음 상태로 업데이트)
            board[x, y] = current_player

    if not X:
        print("Error: No data found to process.")
        return

    # 리스트를 NumPy 배열로 변환 (int8 사용하여 메모리 절약)
    X = np.array(X, dtype=np.int8)
    Y = np.array(Y, dtype=np.int16)
    P = np.array(P, dtype=np.int8)
    
    print(f"Final dataset shape: X={X.shape}, Y={Y.shape}, P={P.shape}")
    print(f"Estimated size: {(X.nbytes + Y.nbytes + P.nbytes) / 1024 / 1024:.2f} MB")
    
    np.savez_compressed(output_file, x=X, y=Y, p=P)
    print(f"Successfully saved to {output_file}")

if __name__ == "__main__":
    # 데이터 양이 많으므로 전체를 처리하되, 저장 방식을 최적화했습니다.
    process_directory('kibo_data', 'omok_dataset.npz')
