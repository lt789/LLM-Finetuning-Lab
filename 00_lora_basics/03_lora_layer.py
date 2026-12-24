import math

import torch
import torch.nn as nn
import torch.nn.functional as F

class LoRALinear(nn.Module):
    def __init__(self, linear, rank=8, alpha=16):
        super().__init__()

        # 保存原始线性层
        self.linear = linear

        # 冻结原始模型参数
        for param in self.linear.parameters():
            param.requires_grad = False

        self.rank = rank
        self.alpha = alpha

        # 缩放因子
        self.scaling = alpha / rank

        in_features = linear.in_features
        out_features = linear.out_features

        # 定义LoRA矩阵A
        self.lora_A = nn.Parameter(torch.empty(rank, in_features))
        # 定义LoRA矩阵B
        self.lora_B = nn.Parameter(torch.zeros(out_features, rank))

        # A随机初始化
        nn.init.kaiming_normal_(self.lora_A, a=math.sqrt(5))

    def forward(self, x):

        # 原始模型输出
        original_output = self.linear(x)

        # LoRA 分支
        lora_output = F.linear(x, self.lora_A)

        lora_output = F.linear(
            lora_output,
            self.lora_B
        )

        # 合并两个分支
        return original_output + self.scaling * lora_output
    
if __name__ == "__main__":

    torch.manual_seed(42)

    # 原始线性层
    linear = nn.Linear(
        512,
        512,
        bias=False
    )

    # 加入 LoRA
    model = LoRALinear(
        linear,
        rank=8,
        alpha=16
    )

    x = torch.randn(4, 512)

    original = linear(x)

    output = model(x)

    print("输出形状:", output.shape)

    print(
        "初始化后输出是否一致:",
        torch.allclose(original, output)
    )

    print("-" * 50)

    # 查看模型参数
    for name, param in model.named_parameters():

        print(
            name,
            param.shape,
            "是否训练:",
            param.requires_grad
        )

    # 统计参数量
    total_params = sum(
        p.numel()
        for p in model.parameters()
    )

    trainable_params = sum(
        p.numel()
        for p in model.parameters()
        if p.requires_grad
    )

    print("-" * 50)

    print("总参数量:", total_params)

    print("可训练参数量:", trainable_params)