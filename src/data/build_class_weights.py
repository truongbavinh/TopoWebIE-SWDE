import os
import glob
import torch
import numpy as np
from tqdm import tqdm
import torch.serialization
from torch_geometric.data import Data

# === Cho phép load file .pt từ PyG ===
torch.serialization.add_safe_globals([Data])

GRAPH_DIR = "graph_pt_output"
# Các nhãn cần được định nghĩa chính xác theo domain của bạn
BIO_LABELS = [
    "O", "B-model", "I-model",
    "B-price", "I-price",
    "B-engine", "I-engine",
    "B-fuel_economy", "I-fuel_economy"
]
num_classes = len(BIO_LABELS)
label2id = {l: i for i, l in enumerate(BIO_LABELS)}

# Khởi tạo mảng tần suất với 0
freq_array = np.zeros(num_classes)
print(f"🔍 Đang đếm nhãn từ các file .pt trong: {GRAPH_DIR}")

all_files = glob.glob(os.path.join(GRAPH_DIR, "*.pt"))
if not all_files:
    print("❌ Không tìm thấy file .pt. Dừng lại.")
    exit()

for f in tqdm(all_files):
    try:
        data = torch.load(f, weights_only=False)
        y = data.y
        
        # Sửa lỗi logic đếm nhãn để xử lý cả 1D và 2D
        if y.dim() == 1:
            # Trường hợp nhãn 1D: Chuyển sang one-hot rồi cộng dồn
            one_hot_y = torch.zeros(y.shape[0], num_classes, dtype=torch.float32)
            one_hot_y[torch.arange(y.shape[0]), y] = 1
            freq_array += one_hot_y.sum(dim=0).numpy()
        elif y.dim() == 2:
            # Trường hợp nhãn 2D (đa nhãn): Cộng dồn trực tiếp
            freq_array += y.sum(dim=0).numpy()
        else:
            print(f"⚠️ Dữ liệu nhãn không hợp lệ trong file {f}. Kích thước: {y.dim()}")
            continue
    except Exception as e:
        print(f"⚠️ Lỗi khi load file {f}: {e}")

total_samples = np.sum(freq_array)
if total_samples == 0:
    print("❌ Tổng số mẫu nhãn là 0. Không thể tính toán trọng số.")
    exit()

# === Tính toán trọng số ===
# Sử dụng công thức nghịch đảo tần suất lớp
weights = total_samples / (freq_array + 1e-6) # Cộng một số nhỏ để tránh chia cho 0
weights_tensor = torch.tensor(weights, dtype=torch.float32)

# === SỬA LỖI TẠI ĐÂY ===
# Tạo một bản sao hoặc sử dụng phép gán không inplace để tránh lỗi
if "O" in label2id and freq_array[label2id["O"]] > 0:
    weights_tensor = weights_tensor / weights_tensor[label2id["O"]].clone()
else:
    print("Cảnh báo: Lớp 'O' không tồn tại hoặc có tần suất 0. Trọng số không được chuẩn hóa theo lớp 'O'.")

print("\n--- Tần suất nhãn ---")
for i, label in enumerate(BIO_LABELS):
    print(f"{label}: {freq_array[i]/total_samples:.6f} (Count: {int(freq_array[i])})")

print("\n--- Trọng số cuối cùng được lưu ---")
for i, label in enumerate(BIO_LABELS):
    print(f"{label}: {weights_tensor[i].item():.4f}")

torch.save(weights_tensor, "class_weights.pt")
print("\n✅ Đã lưu class_weights.pt")