# Attention-Ray-Spatial-Mamba
Core Idea

Most Vision Mamba methods focus on how to flatten spatial data into a one-dimensional token sequence. Different approaches mainly differ in their scan order, such as row scan, column scan, zigzag scan, cross scan or ring scan. Although these strategies preserve different spatial relationships, Mamba still processes a sequence of individual tokens.

This framework takes a different perspective. Instead of designing another scan order, it first organizes spatial information into spatial states, and then lets Mamba propagate these states. The goal is to transform spatial structures into a sequence that better matches the state-space modeling mechanism of Mamba, rather than simply rearranging tokens.

⸻

Framework Overview

1. Attention Ray Generation

Given a spatial location, the model predicts an attention ray representing the direction that is currently most relevant to the task.

The attention ray is not used as an attention weight. Instead, it serves as a routing path for organizing spatial information before it is processed by Mamba.

2. Multi-Ring Spatial Representation

The surrounding space is divided into multiple concentric rings centered on the current location.

Outer rings provide coarse global context, while inner rings preserve fine local details. This naturally separates information according to spatial distance instead of flattening everything into a single sequence.

3. Bidirectional Ring Mamba

Each ring is converted into a circular sequence and processed by a bidirectional Mamba.

Scanning from both directions allows information to propagate around the entire ring, producing a contextual representation for each distance level rather than treating every point independently.

4. Ray-Guided Spatial State Construction

The attention ray intersects each spatial ring and extracts the corresponding ring representations.

Since every ring has already aggregated its internal context, the extracted features become spatial states instead of raw spatial tokens.

These states are then arranged from far to near, forming a Spatial State Sequence suitable for Mamba.

5. Radial State Propagation

The spatial state sequence is processed from the outermost ring toward the center.

Distant states establish global context first, while progressively closer states refine the representation until the target location becomes the final state.

Instead of modeling temporal order, Mamba now models the propagation of spatial context.

6. Mamba-based Zooming

During radial propagation, the Mamba state indicates which regions deserve more attention.

Regions with higher importance can be revisited using denser spatial sampling, allowing the framework to progressively zoom from coarse global understanding to fine local perception.

7. Iterative Update

The updated Mamba state is used to predict a new attention ray.

The framework then rebuilds the spatial state sequence and repeats the process, enabling iterative spatial reasoning instead of relying on a single fixed scan path.

⸻

Why This Design?

Rather than introducing another scan order, this framework focuses on how spatial information is organized before entering Mamba.

The attention ray determines where information should be gathered, bidirectional ring Mamba integrates local spatial context, and radial Mamba propagates information across different spatial scales.

As a result, Mamba operates on a Spatial State Sequence instead of a flattened token sequence, providing a more natural way to model spatial structures with state-space models.

⸻

Potential Applications

This framework can be applied to image understanding, video analysis, point clouds, medical imaging, robotics, autonomous driving, remote sensing, and other tasks that require efficient spatial reasoning.

extension:

1. The attention ray does not necessarily scan from outside to inside or vice versa; instead, after a bidirectional scan, the data from both sides of a specific pixel along the ray can be captured. This allows maintaining the center point fixed while dynamically focusing on any position by reusing precomputed results cached on each ring.

2. For video tasks, if multiple frames are sampled and processed as a batch, the outer rings can have a lower sampling frequency than the inner rings.

3. The outer ring can adjust its sampling density in an equal-density manner compared to the inner ring.
4. Training can be conducted using data from FPS shooting games (gun practice) or data from mouse and eye-tracking devices.

# Attention-Ray-Spatial-Mamba

核心思想

现有的 Vision Mamba 大多关注如何将二维或三维空间展开为一维 Token 序列。不同方法主要通过设计不同的扫描路径来保留空间关系，例如行扫描、列扫描、交叉扫描、窗口扫描或环形扫描等，但本质上仍然是让 Mamba 按照 Token 序列进行状态传播。

这个框架采用了不同的思路。与其继续设计新的扫描顺序，不如先重新组织空间信息，再交给 Mamba 进行建模。整个框架首先利用注意力射线组织空间结构，再结合环内信息融合和环间状态传播，将空间数据转换为更加适合 Mamba 建模的空间状态序列（Spatial State Sequence），使 Mamba 建模的不再是简单的 Token 序列，而是具有空间语义和距离关系的状态序列。

⸻

框架流程

1. 注意力射线生成

模型根据当前特征、上一阶段结果或任务输出生成一条注意力射线，用于表示当前最值得关注的空间方向。

这里的注意力射线并不是传统意义上的 Attention 权重，而是作为后续空间状态组织和传播的参考路径。

2. 构建空间环

以当前处理位置为中心，根据空间距离建立多个同心空间环。

外层空间环表示较远区域，保留全局环境信息；内层空间环表示较近区域，保留更多局部细节。整个空间按照距离形成由粗到细的层次结构，而不是直接展开为固定长度的一维序列。

3. 双向 Mamba 融合环内信息

每一个空间环分别展开为环形序列，并利用双向 Mamba 从两个方向进行状态传播。

双向扫描能够充分融合整个空间环内部的信息，使每个空间环最终形成一个具有完整上下文信息的空间状态，而不是若干相互独立的局部特征。

4. 沿注意力射线组织空间状态

注意力射线依次穿过不同距离的空间环，并从每一个空间环中提取对应位置的空间状态。

由于每个空间环已经完成上下文融合，因此射线读取的是空间状态，而不是原始 Token。随后按照由远到近的顺序组织这些状态，形成适用于 Mamba 建模的空间状态序列（Spatial State Sequence）。

5. 径向 Mamba 状态传播

空间状态序列按照距离由远到近输入 Mamba。

远距离状态首先建立全局空间记忆，随后中距离状态不断补充环境信息，最后近距离状态更新局部细节，实现空间上下文逐步向中心目标汇聚。

这里 Mamba 所传播的是空间距离上的状态，而不是传统意义上的时间顺序。

6. 基于 Mamba 的动态变焦

在径向状态传播过程中，Mamba 可以根据当前状态判断哪些区域更值得进一步关注。

对于重要区域，可以缩小观察范围并提高采样密度；对于背景区域，则保持较低分辨率表示，从而实现由全局到局部的逐步聚焦。

7. 状态反馈

完成一次状态传播后，模型利用当前状态重新预测新的注意力射线，并重新组织空间状态序列。

通过不断重复这一过程，模型能够逐步优化空间理解，而不是依赖一次固定的扫描路径完成整个推理过程。

⸻

与传统 Vision Mamba 的区别

传统 Vision Mamba 更关注如何设计新的扫描路径，本质上仍然是在构建 Token 序列。

这个框架更关注如何组织空间信息。注意力射线负责确定空间组织方向，双向 Mamba 完成环内信息融合，径向 Mamba 建立不同距离之间的状态传播，最终将二维或三维空间转换为适合状态空间模型处理的空间状态序列（Spatial State Sequence）。

换句话说，重点不再是”如何扫描 Token”，而是”如何构建能够充分表达空间关系的状态序列”，使 Mamba 更自然地完成空间建模。

⸻

应用方向

该框架适用于图像理解、视频分析、三维点云、医学影像、遥感检测、机器人感知、自动驾驶以及其他需要空间建模和区域聚焦的视觉任务。

扩展：
1. 注意力射线不一定从外向内或者从内向外，也可以双向扫描后，取射线所经过的某个像素点的两侧双向的扫描数据，这样就可以保持中心点位置不动，利用各个圈上原有缓存的计算结果，动态聚焦任意位置。
2. 对于视频任务，如果以多张图片为一个批次采样识别，外侧环的采样频率可以比内侧环更低。
3. 外侧环可以比内侧环等密度地调整环上采样点密度。
4. 可以使用FPS射击游戏（练枪）的数据或者鼠标和眼动仪的数据进行训练。
