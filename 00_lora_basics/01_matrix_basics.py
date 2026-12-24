import torch

# 设置随机种子，保证实验可以复现
torch.manual_seed(42)

# 原始权重矩阵
in_features = 4096
out_features = 4096

# LoRA的秩
rank = 8

# 初始化原始权重矩阵
W = torch.randn(out_features, in_features)

# 初始化LoRA的低秩矩阵
A = torch.randn(rank, in_features)
B = torch.randn(out_features, rank)

# LoRA权重增量
delta_W = B @ A  # 矩阵乘法，得到增量矩阵

print("原始权重矩阵 W 的形状:", W.shape)
print("矩阵A 的形状:", A.shape)
print("矩阵B 的形状:", B.shape)
print("LoRA权重增量 delta_W 的形状:", delta_W.shape)
print("-" * 50)

# 统计参数数量
original_params = W.numel()  # 原始权重矩阵的参数数量
lora_params = A.numel() + B.numel()  # LoRA的参数数量
print("原始权重矩阵参数数量:", original_params)
print("LoRA参数数量:", lora_params)
print("可训练参数占比:",
      f"{lora_params / original_params * 100:.4f}%")
print("参数减少比例:",
      f"{(original_params - lora_params) / original_params * 100:.4f}%")
