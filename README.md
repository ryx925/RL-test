# SFTRL 轻量迁移版

## 背景与出行修订版活动链数据

[2026-12-17 背景与出行修订版](datasets/activity_chains_refined_20261217/README.md) 包含 1,677 个切块和 10,077 条边。其中训练集 1,167 条，验证集 249 条，测试集 261 条。提供[本版提示词](datasets/activity_chains_refined_20261217/system_prompt.txt)、修订对照和独立复核记录。


## 相邻有向边版活动链数据

[2026-12-16 相邻有向边版](datasets/activity_chains_adjacent_20261216/README.md) 包含 1,677 个切块和 10,396 条边。每个人的活动按 `sequence` 顺序逐个相连，同地活动也连边。训练时请使用[本版提示词](datasets/activity_chains_adjacent_20261216/system_prompt.txt)。

## 加入思考链后的活动链训练数据

[2026-12-15 结构化思考链版](datasets/activity_chains_cot_20261215/README.md) 含 894 条真实文本和 273 条生成文本，其中 221 条切块包含至少 8 个活动的单人链。提供带证据的标注和对话式 SFT 数据，原始答案及验证、测试划分保持不变。

## 原实验环境

包含 grpo_v2 脚本、冻结数据、sft_epoch3 LoRA 及 runtime 依赖代码。基础模型和离线环境不上传。
冻结 SFT 是 LoRA，不能脱离 Qwen3-1.7B 基础模型运行。不要重新运行 prepare_data.py 修改冻结输入。

## 系统
原代码导入 Linux resource 模块，Windows 原生 Python 无法直接运行。推荐 Windows + WSL2 Ubuntu 24.04；原生 Ubuntu 也可以。
要求 NVIDIA CUDA GPU；原配置使用 BF16。目标显卡型号、显存尚未确认，需运行下列检查及实际模型加载。

Windows 管理员 PowerShell：
```powershell
wsl --install -d Ubuntu-24.04
wsl --update
wsl -l -v
```
按提示重启、建立 Ubuntu 用户，确认 VERSION 为 2。在 Windows 安装适配显卡的最新 NVIDIA 驱动；不要在 WSL 安装 Linux NVIDIA 驱动。

## Ubuntu 内安装
建议将项目放在 Linux home 下。以下命令全部在 Ubuntu Bash 执行：
```bash
sudo apt update
sudo apt install -y git python3.12-venv python3-pip
mkdir -p ~/projects
cd ~/projects
git clone https://github.com/ryx925/RL-test.git
cd RL-test
sha256sum --check SHA256SUMS
python3.12 -m venv ~/.venvs/sftrl
source ~/.venvs/sftrl/bin/activate
python -m pip install --upgrade pip
python -m pip install torch==2.11.0 --index-url https://download.pytorch.org/whl/cu128
python -m pip install -r requirements.txt
python -m pip check
nvidia-smi
python -c "import torch; print(torch.__version__); assert torch.cuda.is_available(); assert torch.cuda.is_bf16_supported(); print(torch.cuda.get_device_name(0)); x=torch.randn(256,256,device='cuda',dtype=torch.bfloat16); print((x@x).float().mean().item())"
```
版本取自原环境清单；本迁移副本未在目标电脑安装或完成 GPU 训练验证。完整历史清单 original-environment.txt 仅供追溯，不要整体 pip install（包含本地项目包和无关依赖）。

## 单独下载基础模型
首次下载需要网络，不要提前设置 HF_HUB_OFFLINE=1：
```bash
hf download Qwen/Qwen3-1.7B --local-dir models/Qwen3-1.7B-modelscope
```
下载后可执行 `sha256sum --check BASE_MODEL_SHA256SUMS` 对照原始基础模型。若配置或权重哈希不一致，应先核对模型版本，不要宣称完全复现。模型来源 https://huggingface.co/Qwen/Qwen3-1.7B 。

## 检查、训练与评估
每次新开 Ubuntu 终端先运行：
```bash
cd ~/projects/RL-test
source ~/.venvs/sftrl/bin/activate
export HF_HUB_OFFLINE=1
python grpo_v2/train.py --check
```
预期 train=319 test=52 epochs=5 cap=1536。此检查不加载完整模型，不代表显存充足。确认后训练：
```bash
python -u grpo_v2/train.py
```
中断后已有 grpo_v2/run/resume.pt 才使用：
```bash
python -u grpo_v2/train.py --resume
```
训练结束后评估；输出目录须尚不存在：
```bash
python grpo_v2/evaluate.py --output-dir grpo_v2/eval_final
python grpo_v2/evaluate.py --adapter grpo_v2/sft_epoch3 --output-dir grpo_v2/eval_sft
```
训练会查询 nvidia-smi 温度，75°C 暂停、降至 70°C 继续。如温度查询不受支持需适配温控代码。

参考：https://learn.microsoft.com/en-us/windows/wsl/install
https://docs.nvidia.com/cuda/wsl-user-guide/
https://pytorch.org/get-started/previous-versions/

## SFT 训练与测试

100 条无 age 标签训练样本、50 条测试样本、三轮训练和最终检查点测试的完整流程见 [sft/README.md](sft/README.md)。
