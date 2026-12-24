"""用第三课的 LoRA 层拟合已知秩的权重变化。"""

import importlib
import torch
from torch import nn

# 第一部分：导入自己编写的 LoRA 层
LoRALinear = importlib.import_module(
    "03_lora_layer"
).LoRALinear


# 第二部分：定义实验函数
def experiment(rank=4, steps=300, verbose=True):

    torch.manual_seed(42)

    # 第三部分：创建原始模型
    base = nn.Linear(32, 16, bias=False)

    frozen = base.weight.detach().clone()

    # 第四部分：构造真实权重变化
    delta = torch.randn(16, 4) @ torch.randn(4, 32) / 10

    # 第五部分：生成训练数据
    x = torch.randn(640, 32)

    y = x @ (frozen + delta).T

    # 第六部分：创建 LoRA 模型
    model = LoRALinear(
        base,
        rank=rank,
        alpha=2 * rank
    )

    assert torch.allclose(model(x), base(x))

    # 第七部分：选择可训练参数
    params = [
        p for p in model.parameters()
        if p.requires_grad
    ]

    # 第八部分：创建优化器
    opt = torch.optim.Adam(params, lr=0.02)

    # 第九部分：模型训练
    for step in range(steps):

        loss = nn.functional.mse_loss(
            model(x[:512]),
            y[:512]
        )

        opt.zero_grad()

        loss.backward()

        opt.step()

        if verbose and step % 50 == 0:
            print(
                f"step {step:3} | train MSE {loss.item():.7f}"
            )

    # 第十部分：验证原始权重是否被冻结
    assert torch.equal(frozen, base.weight)

    # 第十一部分：测试模型
    with torch.no_grad():

        mse = nn.functional.mse_loss(
            model(x[512:]),
            y[512:]
        ).item()

    # 第十二部分：返回实验结果
    return rank, sum(p.numel() for p in params), mse


if __name__ == "__main__":

    print(
        "rank, trainable, test MSE:",
        experiment()
    )