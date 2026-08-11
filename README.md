# Attention-Ray-Spatial-Mamba

## Core Idea

Most Vision Mamba methods focus on how to flatten two-dimensional or three-dimensional spatial data into a one-dimensional token sequence. Different approaches mainly differ in their scan order, such as row scan, column scan, zigzag scan, cross scan, window scan, or ring scan. Although these strategies preserve different spatial relationships, Mamba still processes a sequence of individual tokens.

This framework takes a different perspective. Instead of designing another fixed scan order, it first organizes spatial information into reusable spatial states and then allows Mamba to propagate and query these states. The goal is to transform spatial structures into a representation that better matches the state-space modeling mechanism of Mamba, rather than simply rearranging raw tokens.

The key idea is to precompute and cache the bidirectional Mamba hidden states at every position of each spatial ring. An attention ray does not need to rescan the original spatial tokens. It retrieves the cached states intersected by the ray and organizes them into a radial Spatial State Sequence.

The framework can either compute one or a few task-relevant attention rays on demand, or precompute the states of multiple candidate directions and activate only a small subset for the current task. This provides a reusable spatial state memory that supports directional querying, arbitrary focal positions, and iterative spatial reasoning.

---

## Framework Overview

### 1. Multi-Ring Spatial Representation

Given a spatial center, the surrounding space is divided into multiple concentric rings according to spatial distance.

Outer rings represent distant regions and provide global context, while inner rings preserve local spatial details. This creates a distance-aware spatial hierarchy instead of directly flattening the entire image into a single fixed sequence.

The center can remain fixed for global recognition tasks or be defined according to the current object, sensor, camera, or task state.

### 2. Bidirectional Ring State Cache

Each spatial ring is converted into a circular or closed-loop sequence and processed by Mamba in both directions.

At every ring position, the forward hidden state summarizes information propagated from one side of the ring, while the backward hidden state summarizes information propagated from the other side.

Instead of collapsing the entire ring into a single descriptor, the framework preserves and caches the bidirectional hidden-state pair at every ring position.

As a result, every ring position becomes an addressable spatial state. Different rings can be processed independently and in parallel, and the resulting state cache can be reused by different attention rays and reasoning steps.

### 3. Attention Ray Computation and Activation

The attention ray is not a traditional attention weight and does not need to rescan the raw image tokens.

It acts as an address or routing coordinate over the precomputed ring-state cache.

The framework supports two basic execution modes.

In the on-demand mode, the model predicts and computes only one or a few task-relevant attention rays.

In the precomputation mode, the framework computes the states of multiple candidate directions in advance and activates only a small subset during the current task or reasoning step.

The attention ray therefore determines which cached spatial states are retrieved, rather than defining another fixed token scan order.

### 4. Ray-Guided Spatial State Construction

An activated attention ray intersects each spatial ring and retrieves the cached bidirectional state at the corresponding intersection.

Since each retrieved state has already received contextual information from both sides of its ring, the ray reads spatial states rather than raw spatial tokens.

The states retrieved from different rings are organized according to spatial distance, forming a Spatial State Sequence suitable for radial state propagation.

Changing the ray direction does not require recomputing the ring Mamba states. It only changes which cached position is read from each ring.

### 5. Bidirectional Radial State Convergence

The Spatial State Sequence is processed by a radial Mamba.

The final receiving position does not need to be the spatial center. It can be any focal point along the activated attention ray.

For an arbitrary focal position, radial states can propagate from both the inner and outer parts of the sequence toward the selected focal point.

The focal state therefore receives contextual summaries from all spatial rings through two levels of bidirectional state propagation:

1. information propagates from both sides of each ring toward the ring-ray intersection;
2. information propagates from both sides of the radial sequence toward the selected focal point.

Because the spatial rings cover the complete input space, the resulting focal state obtains a global receptive field while preserving an explicit spatial focus.

### 6. Iterative State Querying

After a focal state has been generated, the updated state can be used to select another attention ray, activate additional directions, or change the focal position.

The ring-state cache does not need to be reconstructed during every iteration. Multiple queries can reuse the same precomputed bidirectional hidden states.

This allows the framework to perform iterative spatial reasoning without repeatedly scanning the complete spatial input.

---

## Why This Design?

Rather than introducing another fixed scan order, this framework focuses on how spatial states are constructed, stored, addressed, and reused.

Bidirectional ring Mamba converts each ring into a collection of position-preserving contextual states. The attention ray retrieves states from this cache instead of rescanning raw tokens. Bidirectional radial Mamba then converges the selected ring states toward an arbitrary focal position.

The framework therefore follows an encode-once, query-many principle.

Mamba operates on reusable Spatial State Sequences and focal global states instead of a single flattened token sequence.

---

## Potential Applications

The framework can be applied to image understanding, video analysis, visual search, small-object recognition, point clouds, medical imaging, remote sensing, robotics, autonomous driving, active camera control, embodied perception, and other tasks requiring efficient spatial reasoning.

It is especially suitable for sequential or interactive environments in which the model must repeatedly determine where relevant information is located and how the current spatial state should guide the next observation or action.

---

## Extensions and Explainations
1. For image grids, square rings can be constructed using Chebyshev distance.Pixels with the same Chebyshev distance belong to the same square ring. The ring index directly represents the distance from the center and can be added to the input as a distance embedding. This makes it easier for Mamba to distinguish inner, middle, and outer spatial states.

2. The framework can calculate only one or a few attention rays when needed, or calculate multiple candidate directions in advance and cache their ray states. For each task, only a small subset of directions is activated. Multiple rays can be activated together, while a direction-separation rule prevents them from repeatedly focusing on the same region.

3. Inner rings can preserve detailed features, while outer rings use fewer sampling points or local segment pooling. An outer ring should retain several directional sections instead of being reduced to one value. If a peripheral section becomes important, the model can return to its original features for more detailed processing.

4. For video tasks, inner rings can be updated more frequently than outer rings. Peripheral states can be reused across several frames and updated according to motion, optical flow, or camera changes. Large viewpoint changes require rebuilding the cache, while small changes can use approximate position adjustment.

5. During repeated reasoning, the model can activate additional rays when the current prediction remains uncertain. It can also lower the priority of recently visited positions, remember a small number of important focus states, and select the next direction according to which region is most likely to improve the current prediction.

6. Calculating coarse states in many directions and activating only a few of them can be viewed as a biomimetic form of covert attention. The spatial center remains fixed while the model concentrates processing on an off-center position. The selected focus can then guide a camera, sensor, head, or cursor movement, bringing the target closer to the center in the next observation.

7. FPS shooting games provide a natural example. The crosshair remains the center of the Chebyshev square rings, while an activated ray selects an off-center opponent, moving object, entrance, or dangerous region. Bidirectional ring states and ray states are combined at that focus point. Its displacement from the crosshair is then used to predict camera yaw and pitch, allowing mouse movement to bring the target toward the crosshair in the next frame.

8. Training data can include FPS gun-practice recordings, synchronized gameplay video, target events, mouse trajectories, camera poses, and eye-tracking measurements. Gaze data can supervise the selected focus, while mouse and camera movement supervise the resulting action. Mouse sensitivity, DPI, field of view, and screen resolution should be normalized by converting raw mouse movement into camera-angle changes.

9. Scale-Invariant Feature Transform (SIFT) operators or Difference of Gaussians (DoG) can be introduced as a low-level, unconditional reflex feature radar. During the spatial-ring preprocessing stage, they rapidly capture physical edges, corners, and sudden surprise points in the image, replacing blind or random ray addressing. Attention rays can be directly guided by the geometric coordinates of these SIFT feature points, reducing ray addressing overhead from dense exhaustive search to sparse feature-point level.

10. The spatial center and focus coordinates do not need to be fixed at the geometric center of the image; instead, they support dynamic displacement driven by model predictions or the hit points of SIFT features. When a ray locks onto a specific feature point, the framework can instantly "saccade" and anchor the coordinate center to that feature point location, achieving a dynamic local airdrop of the high-resolution inner rings. This perfectly replicates the physiological eye-movement law of human vision: "peripheral capture of mutations \rightarrow saccadic redirection \rightarrow foveal deep focusing."

11. SIFT, DoG, or a lightweight convolutional network can first generate multiple sparse feature points across the image. The feature point closest to the center of the overall feature-point distribution can then be selected as the spatial core, around which concentric spatial rings are constructed.

12. Attention rays are drawn from the core toward the other feature points. Each ring is fully processed by clockwise and counterclockwise Mamba propagation, but the two directional states are stored only at the intersections between the rings and attention rays, forming a globally propagated but sparsely read spatial-state cache.

13. An anti-attention ray can be determined from the largest angular gap between the attention rays. This direction is used as the start and end seam of the closed ring sequences, keeping the artificial Mamba sequence boundary away from important feature directions.

14. Each attention ray collects the bidirectional states from its intersections with different spatial rings and forms an independent radial Spatial State Sequence. The outputs of multiple rays are then weighted and fused at the core to produce the final spatial representation.

15. As a further extension, the spatial core can move between feature points. The current focal point uses attention-ray information to select the next feature point, allowing multiple focal transitions until the model produces a termination signal, forming a sequential visual scanpath similar to eye movements.
---

# Attention-Ray-Spatial-Mamba

## 核心思想

现有的 Vision Mamba 大多关注如何将二维或三维空间展开为一维 Token 序列。不同方法主要通过设计不同的扫描路径来保留空间关系，例如行扫描、列扫描、交叉扫描、窗口扫描、之字形扫描或环形扫描等，但本质上仍然是让 Mamba 按照一维 Token 序列进行状态传播。

这个框架采用不同的思路。与其继续设计新的固定扫描顺序，不如先将空间信息组织成可以重复利用的空间状态，再让 Mamba 对这些状态进行传播和查询。其目标不是简单地重新排列原始 Token，而是将空间结构转换成更加适合状态空间模型建模的表示。

框架的关键是预先计算并缓存每一个空间环上每个位置的双向 Mamba 隐状态。注意力射线不需要重新扫描原始空间 Token，而是读取射线与各个环相交位置的缓存状态，再将它们组织成径向空间状态序列。

框架既可以按需只计算一条或少量与当前任务相关的注意力射线，也可以提前计算多个候选方向的状态，再根据当前任务稀疏激活其中少量射线。由此可以构建一种可复用的空间状态记忆，支持方向查询、任意焦点聚焦和迭代空间推理。

---

## 框架流程

### 1. 多环空间表示

给定一个空间中心，根据空间距离将周围区域划分为多个同心空间环。

外层空间环表示较远区域并提供全局上下文，内层空间环表示较近区域并保留局部空间细节。整个空间由此形成具有距离层次的表示，而不是被直接展开成单个固定序列。

空间中心可以在全局识别任务中保持固定，也可以根据当前目标、传感器、摄像机或任务状态进行定义。

### 2. 双向环形 Mamba 状态缓存

每一个空间环被组织成环形或闭合序列，并分别从两个方向输入 Mamba。

环上每个位置的正向隐状态概括从环的一侧传播而来的信息，反向隐状态则概括从另一侧传播而来的信息。

框架不会将整个空间环压缩成单个描述符，而是保存并缓存环上每个位置的双向隐状态对。

因此，环上的每个位置都成为一个可以寻址的空间状态。不同空间环可以彼此独立地并行计算，得到的状态缓存可以被不同注意力射线和推理步骤重复使用。

### 3. 注意力射线计算与激活

注意力射线不是传统的 Attention 权重，也不需要重新扫描原始图像 Token。

它是预计算环状态缓存中的地址或路由坐标。

框架支持两种基本执行模式。

在按需模式中，模型只预测并计算一条或少量与当前任务相关的注意力射线。

在预计算模式中，框架提前计算多个候选方向的状态，并在当前任务或推理步骤中只激活其中少量方向。

因此，注意力射线决定从缓存中读取哪些空间状态，而不是定义另一种固定 Token 扫描顺序。

### 4. 基于射线的空间状态构建

被激活的注意力射线与不同空间环相交，并读取相交位置上的双向缓存状态。

由于每个被读取的状态已经接收到来自空间环两侧的上下文信息，因此射线读取的是空间状态，而不是原始空间 Token。

从不同空间环读取的状态按照空间距离进行组织，形成适合径向状态传播的空间状态序列（Spatial State Sequence）。

改变射线方向不需要重新计算环形 Mamba，只需要改变从每个空间环中读取的缓存位置。

### 5. 双向径向状态汇聚

空间状态序列继续输入径向 Mamba。

最终接收位置不需要位于空间中心，而可以是被激活注意力射线上的任意焦点。

对于任意焦点，径向状态可以从序列的内侧和外侧分别向被选位置传播。

焦点状态由此通过两级双向状态传播接收来自所有空间环的上下文摘要：

1. 每个环上的信息从两侧向环与射线的交点传播；
2. 所有环的状态从径向序列两侧向被选择的焦点传播。

由于所有空间环共同覆盖完整输入空间，最终焦点状态在保留明确空间焦点的同时获得全局感受野。

### 6. 迭代状态查询

生成一次焦点状态后，更新后的状态可以用于选择另一条注意力射线、激活更多方向或改变焦点位置。

每次迭代不需要重新构建环状态缓存。多个查询可以重复利用相同的双向预计算隐状态。

因此，框架能够在不重复扫描完整空间输入的情况下执行迭代空间推理。

---

## 与传统 Vision Mamba 的区别

传统 Vision Mamba 更关注如何设计新的固定扫描路径，本质上仍然是在构建 Token 序列。

这个框架更关注如何构建、存储、寻址和重复利用空间状态。

双向环形 Mamba 将每个空间环转换为一组保留位置的上下文化状态。注意力射线从缓存中读取状态，而不是重新扫描原始 Token。径向双向 Mamba 再将被选择的环状态向任意焦点汇聚。

因此，该框架遵循“只编码一次，多次查询”的原则。

Mamba 处理的不再是单个展开的 Token 序列，而是可重复利用的空间状态序列和焦点全局状态。

---

## 应用方向

该框架适用于图像理解、视频分析、视觉搜索、小目标识别、三维点云、医学影像、遥感检测、机器人感知、自动驾驶、主动摄像机控制、具身感知以及其他需要高效空间推理的任务。

它尤其适用于序列式或交互式环境，因为模型需要不断判断相关信息位于哪里，以及如何利用当前空间状态指导下一次观察或动作。

---

## 扩展与补充

1. 对于规则图像网格，可以使用切比雪夫距离构建正方形环, 切比雪夫距离相同的像素属于同一个正方形环。环编号可以直接表示该环到中心的距离，并作为距离编码加入输入特征，使 Mamba 更容易区分内层、中层和外层空间状态。

2. 框架可以在需要时只计算一条或少量注意力射线，也可以提前计算多个候选方向并缓存对应的射线状态。每次任务只激活其中少量方向。多条射线可以同时激活，并通过方向间隔限制避免反复聚焦同一区域。

3. 内层空间环可以保留详细特征，外层空间环则减少采样点或进行局部分段池化。外环应继续保留多个方向区间，不能被压缩成一个数值。如果某个外围区间变得重要，模型可以重新读取其原始特征并进行更精细的处理。

4. 对于视频任务，内层空间环可以比外层环更频繁地更新。外围状态可以跨多帧复用，并根据运动、光流或摄像机变化进行更新。视角变化较大时需要重新构建缓存，变化较小时可以进行近似的位置调整。

5. 在重复推理过程中，如果当前预测仍然不确定，模型可以继续激活更多射线。模型还可以降低最近已经访问位置的优先级，记住少量重要焦点，并优先选择最有可能改善当前预测的方向。

6. 提前计算多个方向的粗略状态，再只激活其中少量方向，可以被看作一种仿生隐注意力。空间中心保持固定，但模型将处理过程集中到非中心位置。被选焦点随后可以指导摄像机、传感器、头部或鼠标动作，使目标在下一次观察中靠近中心。

7. FPS 枪战游戏提供了自然示例。准星保持为切比雪夫正方形环的中心，被激活的射线选择非中心的敌方目标、运动物体、入口或危险区域。环形双向状态和射线状态在该焦点进行组合，再根据焦点与准星之间的位移预测摄像机 yaw 和 pitch，使鼠标移动能够在下一帧中将目标带向准星。

8. 训练数据可以包括 FPS 练枪记录、同步游戏视频、目标事件、鼠标轨迹、摄像机姿态和眼动仪数据。眼动数据可以监督模型选择的焦点，鼠标和摄像机变化则监督相应动作。鼠标灵敏度、DPI、视场角和屏幕分辨率应通过将原始鼠标移动转换为摄像机角度变化进行统一。

9. 可以引入 SIFT 算子或高斯差分（DoG）作为底层的无条件反射特征雷达，在空间环预处理阶段快速捕捉图像中的物理边缘、角点与突变惊奇点，替代盲目或随机的射线寻址。注意力射线可直接由 SIFT 特征点的几何坐标进行强力引导，将射线寻址开销从密集穷举降至稀疏的特征点级。

10. 空间中心和焦点坐标无需固定在图像几何中心，而是支持随模型预测或 SIFT 特征点的命中发生动态位移。当射线锁定某个特征点时，框架可将坐标中心瞬间眼跳并锚定至该特征点位置，实现高分辨率内层环的动态局部空投。这完美复刻了人类视觉中“余光捕捉突变-眼跳重定向-中央凹深度对焦”的生理眼动规律。

11. 可以先利用 SIFT、DoG 或轻量卷积网络在全图生成多个稀疏特征点，并选择最接近特征点整体中心的真实特征点作为空间核心，以该点建立向外围扩展的同心空间环。

12. 从中心特征点向其他特征点建立注意力射线。空间环执行完整的顺时针和逆时针 Mamba 状态传播，但只在注意力射线与各空间环的交点处保存两个方向的状态，从而形成“全局传播、稀疏读取”的空间状态缓存。

13. 可以根据所有注意力射线之间的最大空隙计算一条反注意力射线，并将该方向作为所有闭合空间环的扫描起点和终点，使 Mamba 的人工序列边界尽可能远离重要特征方向。

14. 多条注意力射线分别收集不同空间环上的双向交点状态，并形成独立的径向空间状态序列。各射线结果最终在核心位置根据重要程度进行加权融合，得到最终空间表示。

15. 在进一步扩展中，可以允许核心在不同特征点之间跳转：当前特征点根据其他候选特征点的注意力射线结果选择下一个焦点，经过多次跳转后由模型输出终止信号，从而形成类似连续眼动的视觉扫描过程。
