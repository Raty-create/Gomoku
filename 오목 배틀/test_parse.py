import os

def parse_psq_file(file_path):
    moves = []
    try:
        with open(file_path, 'r', encoding='utf-8', errors='ignore') as f:
            for line_num, line in enumerate(f, 1):
                line = line.strip()
                if not line or not line[0].isdigit():
                    continue
                parts = line.split(',')
                if len(parts) >= 2:
                    try:
                        x, y = int(parts[0]), int(parts[1])
                        moves.append((x, y))
                    except ValueError:
                        print(f"Value error in {file_path} at line {line_num}: {line}")
    except Exception as e:
        print(f"General error in {file_path}: {e}")
    return moves

# Test on a few files
base_dir = 'kibo_data'
count = 0
for root, dirs, files in os.walk(base_dir):
    for file in files:
        if file.endswith('.psq'):
            parse_psq_file(os.path.join(root, file))
            count += 1
            if count > 50:
                break
    if count > 50:
        break
print("Test finished.")
