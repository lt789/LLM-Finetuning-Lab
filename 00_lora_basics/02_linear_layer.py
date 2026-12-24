import torch
import torch.nn as nn

torch.manual_seed(42)

# 定义输入数据
batch_size = 4
in_features = 10
out_features = 6

x = torch.randn(batch_size, in_features)

# 创建一个全连接层
linear = nn.Linear(
    in_features,
    out_features,
    bias=False
)

# 使用 PyTorch 全连接层计算
y1 = linear(x)

# 手动使用矩阵乘法计算
W = linear.weight

y2 = x @ W.T

print("输入形状:", x.shape)

print("权重形状:", W.shape)

print("输出形状:", y1.shape)

print("权重是否需要梯度:", W.requires_grad)

print("两种计算结果是否一致:", torch.allclose(y1, y2))

print("-" * 50)

# 冻结原始权重
linear.weight.requires_grad = False

print(
    "冻结后是否需要梯度:",
    linear.weight.requires_grad
)