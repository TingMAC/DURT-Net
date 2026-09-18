# DURT-Net 使用说明

论文：**Memory-augmented Decoupled Unrolling for Misaligned Multi-modal MRI Reconstruction**。

本目录是整理后的 **4.73M 主模型源码发布包**，可以作为 GitHub 仓库内容上传。模型定义保留为 `models/modules/MR_final.py` 中的 `MR_INA`，`nf=32、k=16、stages=6`；网络文件与残差块辅助文件保持原样。

**这不是附带权重的一键复现包。** 本包不含原实验权重、采样掩码、患者划分与原始 MRI 预处理流程；整理期间没有进行 CUDA 编译、训练或指标复现。完整说明见 [英文 README](README.md)。

## 使用步骤

1. 在 Linux/CUDA 环境安装匹配的 PyTorch、torchvision 与编译工具，再安装 `requirements.txt`。原环境记录为 Python 3.8 / torch 1.7.1+cu110 / torchvision 0.8.2+cu110，但这组历史记录未经本次重新验证。模型要求 `torch.fft.fftn/ifftn/fftshift`，需先运行英文 README 的 API 检查。
2. 在 `models/modules/DCNv2` 下运行 `bash make.sh` 编译扩展。
3. 回到仓库根目录，运行 `python -m scripts.check_model`；如需检查一次随机输入前向，再加 `--forward`。
4. 准备同名配对的 8 位单通道 PNG 与原实验的 0/255 二值掩码。按配置填入 `target_root`、`reference_root`、`mask_path`。输入与掩码尺寸必须一致，不在加载时缩放或随机裁剪。
5. 运行训练或测试命令。

```bash
python train_ours.py -opt configs/train_ixi_x4.yaml
python evaluate.py --config configs/test_ixi_x4.yaml --checkpoint checkpoints/ixi_x4.pth --output results/ixi_x4 --gpu 0 --save-images
```

命令中的权重路径是示例，需要提供真实权重。所有命令都在仓库根目录执行。`.yaml` 使用兼容 YAML 的 JSON 格式，方便同时进行不依赖第三方库的配置检查。

## 配置对应关系

| 名称部分 | 数据与模态 | 尺寸 |
|---|---|---|
| `ixi` | 对齐 IXI，目标 T2 / 参考 PD | 256×256 |
| `ixi_misaligned` | 非对齐 IXI，目标 T2 / 参考 PD | 256×256 |
| `fastmri` | 当前源码的 fastMRI，目标 T2 / 参考 T1 | 320×320 |

每组都有 `train` / `test` 与 `x4` / `x8` 配置，共 12 份。它们是基于主配置整理的模板，不能视为已经核实的论文全部实验记录。非对齐数据需要提前生成；加载器不会自动施加错位。默认仅支持单 GPU。

## 输出与统计

- 训练：`experiments/<name>/`；验证提升时保存对应迭代权重及 `Iter_best.pth`，结束保存 `Iter_latest.pth`。
- 测试：逐图 `metrics.csv`、汇总 `summary.json`、实际测试配置与可选重建图片。
- 参数：静态核算总参数 4,731,469，其中训练参数 4,159,437。4.73M 包含冻结 VGG 编码器；实际运行可用检查脚本复核。
- 指标：浮点预测和真值乘以 255 后计算，按图像/切片平均，不是按患者平均。保存的可视化图片不参与指标计算。

## 复现实验行为

原模型的 mu_x1、mu_x2、mu_C、beta 使用普通列表，未注册到参数列表与 state_dict，也不被原优化器更新。本发布包保留该行为。改成 ParameterList 会影响训练和旧权重加载，应作为另一个模型修订版。

本次主要修改外围路径、数据配对、配置与测试入口，详细记录在 [RELEASE_NOTES](docs/RELEASE_NOTES.md)。检查范围见 [VALIDATION](docs/VALIDATION.md)。

## 上传 GitHub

上传本目录的内容即可，不要把旧实验目录或旧 `.git` 历史一起上传。已经提供 `.gitignore`，排除数据、权重、日志、编译缓存与实验输出。注意：通过网页手动上传文件时，也应自行排除这些大文件，不能依赖 `.gitignore` 自动过滤。

当前保留第三方许可证与来源说明，未替作者选择项目级许可证。论文链接、正式引用和可公开的权重可以在确认后补充；README 未虚构 DOI、发表年份或接收状态。
