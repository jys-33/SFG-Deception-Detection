# Demo 动画面板说明文档

每个测试样本展示 10 秒，画面分为上下两行共 8 个模块。

---

## 上行（Row 1）：输入可视化 + 特征提取

### ① Face Frames（人脸帧网格）

**左上角 | 4×4 网格**

展示测试视频中采样的 16 帧人脸图像。原始数据中每个视频包含 32 帧 224×224 的 RGB 人脸，这里等间距采样 16 帧并缩放为 64×64，排列为 4×4 网格。

- 每一行代表视频的时间段（第 1 行 = 开头，第 4 行 = 结尾）
- 这些帧是 ResNet18-GRU 模型（Face 分支）的直接输入
- 动画效果：从左到右逐步展开，模拟视频播放

**对应代码**：`models/ResNet_Xception.py` → `ResNet18_GRU`，输入 shape `(B, 3, 32, 224, 224)`

---

### ② Audio Spectrogram（音频频谱图）

**上行左二 | 224×224 图像**

展示该视频片段对应的 Mel 频谱图。原始音频被转换为 3 通道的频谱图图像（类似于把频谱图当作 RGB 图片处理）。

- 横轴：时间
- 纵轴：频率
- 颜色强度：该频率在该时刻的能量
- 这是 ResNet18_audio 模型（Audio 分支）的直接输入
- 动画效果：从左到右逐步展开

**对应代码**：`models/ResNet_Xception.py` → `ResNet18_audio`，输入 shape `(B, 3, 224, 224)`

---

### ③ OpenFace AUs（面部动作单元）

**上行左三 | 柱状图**

展示 OpenFace 工具提取的面部动作单元（Action Units）的时序平均值。取前 20 个 AU 进行可视化。

- 每根柱子代表一个 AU（如 AU1=内眉上扬, AU4=皱眉, AU12=嘴角上扬等）
- 柱子高度 = 该 AU 在整个视频片段中的平均激活强度
- 红色 = 有激活，深色 = 无激活
- 这些 AU 特征与 Affect（7 维情感特征）拼接后，共同作为 Vision 分支的输入

**对应代码**：`OpenFace_x` shape `(B, 64, 43)` + `x_affect` shape `(B, 64, 7)` → 拼接为 `(B, 50, 64)` → `OpenFace_Affect7_MLP_MLP`

---

### ④ Feature Extraction（特征提取流程图）

**上行右二 | 流程图**

示意性展示三路模态特征的提取与投影过程：

```
V 64 ──┐
A 512 ──┼──→ [→128] ──→ CGA
F 256 ──┘
```

- **V 64**：Vision 分支输出的 64 维特征
- **A 512**：Audio 分支输出的 512 维特征
- **F 256**：Face 分支输出的 256 维特征
- **→128**：LightProjector 将各模态统一投影到 128 维
- **CGA**：Context-Guided Attention 跨模态注意力融合

动画效果：各模块依次亮起，箭头逐条出现，模拟数据流方向。

**对应代码**：
- `modules/project.py` → `LightProjector`（单层 Linear + LayerNorm + GELU + Dropout）
- `modules/context_attention.py` → `ContextGuidedAttention`（4 头多头注意力）
- `models/fusion_net.py` → `FusionModule.forward()`

---

### ⑤ Per-Modality P(Lie)（各模态欺骗概率）

**上行最右 | 横向柱状图**

展示每个模态独立分支的分类结果，即不经过融合、仅靠单模态判断"说谎"的概率。

- **Vision**（红色）：面部行为模态单独预测的 P(Lie)
- **Audio**（蓝色）：音频模态单独预测的 P(Lie)
- **Face**（紫色）：人脸视频模态单独预测的 P(Lie)
- 虚线 = 0.5 决策边界

这个图直观展示了"哪个模态认为更像在说谎"。如果三个模态意见一致，融合结果通常置信度更高；如果分歧大，说明模态间存在信息冲突。

**对应代码**：`FusionModule.forward()` 返回的 `v_logit, a_logit, f_logit`，经过 softmax 得到概率

---

## 下行（Row 2）：推理过程 + 结果

### ⑥ CGA Attention & Prototype Similarity（注意力权重 + 原型相似度）

**下行左侧 | 联合柱状图（跨两列）**

左半部分展示 **CGA 注意力权重**，右半部分展示 **Sinkhorn 原型相似度**。

**左半 — CGA Attention（3 根柱子）：**
- Vision / Face / Audio 三个模态的注意力权重
- 权重之和 = 1（注意力分布）
- 反映了 Context-Guided Attention 模块认为"当前样本应该更关注哪个模态"
- 例如：Face 权重最高 → 模型从人脸表情中获得了最有价值的信息

**右半 — Prototype Similarity（8 根柱子）：**
- 当前样本的融合特征与 8 个原型向量的余弦相似度
- 橙色高亮 = 相似度最高的原型（最近邻原型分配）
- 原型是通过 Sinkhorn-Knopp 算法无监督学习到的全局聚类中心
- 如果一个原型与 Truth 样本和 Lie 样本的相似度都很低，说明该原型代表了一种"中间状态"

**对应代码**：
- Attention：`modules/context_attention.py` → `ContextGuidedAttention.forward()` 返回的 `attn_weights`
- Prototype：`modules/prototype.py` → `PrototypeModule.get_codes()` / 原型向量余弦相似度

---

### ⑦ Prediction（预测结果）

**下行中间 | 置信度条 + 标签**

展示模型的最终融合分类结果。

- **Prediction**：Truth 或 Lie（大字显示）
- **置信度条**：绿色（Truth）或红色（Lie）的条形图，长度 = 置信度百分比
- **Confidence**：具体数值，如 93.4%
- **✓ CORRECT / ✗ INCORRECT**：与真实标签对比

置信度 = softmax 输出中最大类别的概率。高置信度（>90%）表示模型非常确定；低置信度（~50%）表示模型在两个类别间犹豫。

**对应代码**：`FusionModule.forward()` 返回的 `fused_logit` → `softmax` → `argmax`

---

### ⑧ Detail（各模态详细信息）

**下行最右 | 文字面板**

列出三个模态的详细数值：

```
Vision:  T=0.98  L=0.02  Attn=0.34
Face:    T=0.85  L=0.15  Attn=0.33
Audio:   T=0.61  L=0.39  Attn=0.33
```

- **T**：该模态预测为 Truth 的概率
- **L**：该模态预测为 Lie 的概率
- **Attn**：CGA 分配给该模态的注意力权重

这个面板把数字集中展示，方便精确读数。与上方的柱状图互补——柱状图看趋势，这里看具体数值。

---

## 整体数据流总结

```
输入数据                      模型处理                        输出
─────────                   ─────────                     ──────
① 人脸帧 (32×224×224×3)  →  ResNet18-GRU    → 256维  ┐
② 音频频谱 (224×224×3)   →  ResNet18_audio  → 512维  ├── LightProjector ──→ 128维 ──→ CGA Attention ──→ 128维
③ OpenFace AU (64×43)     →  MLP             → 64维   ┘                                    │
                                                                                             ↓
⑤ 各模态 P(Lie)  ←  各分支 classifier                                          ⑦ 最终预测 (Truth/Lie)
⑥ 注意力权重     ←  CGA 内部计算                                               ⑧ 各模态详细概率
   原型相似度    ←  融合特征 @ 原型向量^T                                        置信度 = max(softmax)
```
