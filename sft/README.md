# 无 age 的 SFT 训练与测试

本目录补充 2026 年 12 月 4 日本机训练所用的代码和冻结输入。原训练入口名称 train_sft_lora107.py 沿用早期命名，本次实际训练样本数为 100。

训练使用 Qwen3-1.7B 基础模型新建 BF16 LoRA，3 个 epoch。LoRA r=16、alpha=32、dropout=0.05，学习率 2e-4，AdamW，梯度累积 16，3% 预热后余弦衰减，随机种子 42，输出层 loss 分块 128。该批数据最大序列长度为 2048。每轮保存检查点，第三轮结束后使用温度 0.7 对 50 条测试数据做一次完整测试，生成上限 1024 个新 token。

## 使用

沿用仓库根目录 README 的 WSL、Python 和基础模型安装说明。在仓库根目录且已激活环境时执行下列命令，将模型路径改为本机基础模型目录。

~~~bash
python -u sft/run_experiment.py --model /absolute/path/to/Qwen3-1.7B
~~~

入口直接使用 inputs/train100.jsonl 和 inputs/test50.jsonl。输出默认在 sft/run。若需另一输出目录可指定 --run-dir sft/run_second。

从已完整保存的第 1 轮或第 2 轮检查点恢复训练时，执行下列命令并填写轮数。优化器、调度器和 RNG 均从该轮断点恢复。

~~~bash
python -u sft/code/train_sft_lora107.py --run-dir sft/run --resume-epoch 1
~~~

独立测试某轮检查点时执行：

~~~bash
python sft/code/evaluate_sft_epoch_checkpoint.py --run-dir sft/run --epoch 3 --output-dir sft/run/evaluations/retest-epoch-3
~~~

run/config.json 记录本次模型和数据路径。移动已经准备好的运行目录后，需要调整该配置中的路径。全新训练可直接使用上面的准备与训练入口。

## 文件

- code/train_sft_lora107.py 是训练脚本。
- code/prepare_sft_inputs.py 冻结输入，校验训练测试互不重合并统计 token 长度。
- code/evaluate_sft_epoch_checkpoint.py 测试指定检查点，生成原始答案和 F1。
- code/src 是这次训练使用的无 age 标签、数据读取与评分代码快照。
- inputs 包含当次冻结的 100 条训练和 50 条测试，以及筛选分布说明。历史测试中的审核备注仅保留为来源信息，目标构建只提取规定标签。
- provenance 保存原筛选代码和当次配置。原筛选代码引用原电脑外部的原始数据和元数据，用于追溯筛选逻辑。复现训练使用已经冻结的 inputs。

仓库中的 grpo_v2/sft_epoch3 是原实验的第 3 轮 SFT LoRA。重新训练产物写入 sft/run。
