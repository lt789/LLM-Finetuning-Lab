import argparse

# 训练函数
def train(epochs, rank, lr):
    print('开始训练模型')

    print("训练轮数：", epochs)
    print("LoRA Rank:", rank)
    print("学习率：", lr)

    for epoch in range(epochs):
        print(f"第 {epoch + 1} 轮训练中...")

# 推理函数
def ask(prompt):
    print("开始推理模型")
    print("用户输入：", prompt)

# 评估函数
def evaluate():
    print("开始评估模型")

if __name__ == "__main__":

    #第一步：创建参数解析器
    parser = argparse.ArgumentParser(
        description="大语言模型微调实验"
    )

    # 第二步：定义位置参数
    parser.add_argument(
        "action",
        type=str,
        choices=["train", "ask", "eval"],
        help="指定要执行的操作：train（训练）、ask（推理）、eval（评估）"
    )

    # 第三步：定义可选参数
    parser.add_argument(
        "--epochs",
        type=int,
        default=8,
        help="训练轮数，默认为 8"
    )

    parser.add_argument(
        "--rank",
        type=int,
        default=8,
        help="LoRA Rank，默认为 8"
    )

    parser.add_argument(
        "--lr",
        type=float,
        default=0.0001,
        help="学习率，默认为 0.0001"
    )

    parser.add_argument(
        "--prompt",
        type=str,
        default=None,
        help="用户输入的问题"
    )

    # 第四步：解析命令行参数
    args = parser.parse_args()

    # 打印解析结果
    print(args)

    # 第五步：根据运行模式调用不同函数
    if args.action == "train":
        train(args.epochs, args.rank, args.lr)
    elif args.action == "ask":
        if args.prompt is None:
            print("请提供用户输入的问题（--prompt）")
        else:
            ask(args.prompt)
    elif args.action == "eval":
        evaluate()