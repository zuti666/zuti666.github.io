# 持续学习与数学

Liying Wang · 2026 年 12 月 · 研究笔记

五篇曲率笔记与两篇 Fisher 笔记构成推导主线。M 表示数学主题，C 表示研究问题。可以沿数学路线逐步推导，也可以从研究路线中的一个问题进入相应章节。

[交互知识图谱](https://zuti666.github.io/atlas/) · [英文笔记与交互算例](https://zuti666.github.io/lab/)

## 数学路线

### 1　谁在随机，谁在变化

从一个样本出发，先区分分布与有限观测，再用向量、二阶矩和微分描述样本间的差异。

M01、M03、M02、M13、M14 · 第 01 篇

### 2　从预测到损失

固定输入后，沿模型逐层求导。交叉熵与 KL 何时给出同一个梯度，取决于目标分布是否也在变化。

M04、M05 · 第 01、02 篇

### 3　梯度能预测多远

梯度给出局部斜率。把实际一步拆成方向、长度与积分余项，就能解释为什么沿下降方向走也可能使损失上升。

M06、M09、M15、M17 · 第 03 篇 · [交互算例 · 损失曲率](https://zuti666.github.io/lab/#demo-curvature)

### 4　两层映射的曲率

把余项中的 Hessian 沿链式法则拆开。再让特征和分类头同时移动，找出分别更新时看不到的混合项。

M08 · 第 04、05 篇

### 5　Fisher 对谁取平均

上一段留下了模型二阶项。对模型标签取期望时它为什么消失？换成观测标签或批均值，答案又会怎样变化？

M07 · 第 06、07 篇

### 6　从局部量到实际位移

区分曲率矩阵后，用矩阵向量积读谱，用低秩因子解释更新方向，再沿路径积分，分清端点界与轨迹界。

M16、M19、M10 · 第 08、09、10 篇 · [交互算例 · 因子缩放](https://zuti666.github.io/lab/#demo-lora)

### 7　从分数到长期表现

损失变化还不能告诉我们哪些预测翻转了。看清分数间隔、候选集合和任务次序，才能讨论旧知识与复用成本。

M11、M24、M12 · 第 11、12 篇 · [交互算例 · 记忆的成本](https://zuti666.github.io/lab/#demo-cost)

### 8　选读 · 独立数学支线

沿用前面的向量、函数与关系，分别考察插值、图的依赖、模运算的可逆性和信号平滑。各支线可独立阅读。

M18、M20、M21、M22、M23 · 第 13 篇

## 研究路线

### 1　先确认模型学会了什么

如果五分类的准确率一直是 20%，遗忘量可以等于零。任务矩阵的对角线能帮我们识别这种情况。

C01、M12 · 第 11 篇

### 2　旧分数没变，谁赢了

确认旧任务曾经学会后，把同一组分数分别放进旧类和全部类别中预测。多出的错误有多少来自新候选？

C02、M11 · 第 01、11 篇 · [交互算例 · 类别竞争](https://zuti666.github.io/lab/#demo-forgetting)

### 3　候选没变，查询变了

把上一问的固定量换过来。文档库不动时，一次查询更新是否会让原本领先的文档落到后面？

C06、M24 · 第 11 篇

### 4　同一预测为何走向不同

既然一次更新就可能改变排序，回到更新本身。把同一权重写成两种分解，算出下一步的差别。

C03、M08 · 第 05、09 篇 · [交互算例 · 因子缩放](https://zuti666.github.io/lab/#demo-lora)

### 5　多大的一步才算安全

分解方式会改变有效步长。固定方向后调节长度，观察一阶预测何时与真实损失变化异号。

C04、M06、M09 · 第 03、08 篇 · [交互算例 · 损失曲率](https://zuti666.github.io/lab/#demo-curvature)

### 6　历史保护约束了什么

一步的局部稳定性如何联系旧任务？先辨认重要性矩阵中的标签来源，再看保护项和路径上界各能说明什么。

C05、M07 · 第 06、07、10 篇

### 7　教师信号传递了什么

旧知识也可能由教师分布传给学生。若两个类别编号恰好对调，即使概率向量相同，学生学到的含义还相同吗？

C07、M05 · 第 02、12 篇

### 8　有提示就算学会了吗

把教师信号换成一条可检索的提示，区分即时帮助和独立能力，再看提示的可靠性与有效期何时足以抵偿成本。

C08、M12 · 第 12 篇 · [交互算例 · 提示的可靠性](https://zuti666.github.io/lab/#demo-memory)

## 研究问题的横向对照

这些问题可以互相参照，左右两列没有先修次序。

|问题一|问题二|共同点与区别|
|---|---|---|
|C01 获取、保持与评估协议|C02 分类头、表征与类别竞争|同一批旧样本的总降幅可拆成旧类内部准确率的变化与新候选引入的竞争。前一项可以为负。|
|C01 获取、保持与评估协议|C07 序列无数据蒸馏|获取接近机会水平时，低遗忘很难解释为成功保护。|
|C02 分类头、表征与类别竞争|C06 检索漂移与旧索引兼容|固定候选改变查询，或固定旧分数扩大候选。两者都可能翻转排序。|
|C03 连续低秩适配|C04 扰动、平坦性与梯度响应|因子半径相同，诱导的有效权重半径也可能不同。|
|C03 连续低秩适配|C05 EWC 与 FS-EWC|二次保护所在的参数坐标决定了位移的代价。|
|C04 扰动、平坦性与梯度响应|C05 EWC 与 FS-EWC|邻域查询是共用工具，需要分别验证优化目标和历史保护。|
|C06 检索漂移与旧索引兼容|C08 智能体记忆与参数巩固|检到相似内容与能否正确使用该内容应分别评估。|
|C07 序列无数据蒸馏|C08 智能体记忆与参数巩固|从教师响应或外部经验到参数时，都要验证撤除信息源后的独立能力。|
|C01 获取、保持与评估协议|C08 智能体记忆与参数巩固|用旧任务复测和新情境迁移区分复用、获取与保持。|

## 01　数据、模型与求导，先写清楚谁在变化

二阶曲率一 · M01 M03 M02 M04 M13 M14 C02

同一张旧图换了预测类别，原因可能是特征发生了变化，也可能是新分类行刚好给出了更大的分数。要把这两种机制分开，先把模型画成一个可逐段冻结的复合函数。

### 从一个样本到一次任务

第 $t$ 个任务的联合分布记为 $P_t$。对固定参数 $\theta$，总体风险与经验风险分别为

$$
L_t(\theta)=\mathbb E_{(x,y)\sim P_t}\ell_\theta(x,y),\qquad
\widehat L_t(\theta)=\frac{1}{n_t}\sum_i\ell_\theta(x_i,y_i).
$$

只要每个样本的边缘分布都是 $P_t$ 且损失可积，固定参数处的经验均值就无偏。各样本是否独立还会影响均值的方差。例如，把同一个样本复制十遍不会降低方差。训练得到的 $\hat\theta$ 已依赖训练集，固定参数处的无偏性不能直接推出泛化误差为零。

### 顺着一次反向传播读矩阵

设 $e=f_\phi(x)\in\mathbb R^d$、$W\in\mathbb R^{K\times d}$、$z=We$、$p=\operatorname{softmax}(z)$。梯度均用列向量，标签 $y$ 是总和为 1 的概率向量。交叉熵对 logits 的梯度为 $r=p-y$。由微分 $dz=W\,de+(dW)e$ 得

$$
\nabla_\phi\ell=J_e^\top W^\top r,\qquad
\nabla_W\ell=r e^\top.
$$

检验维度比背诵公式可靠。第一式给出一个与 $\phi$ 同维的向量。第二式给出一个 $K\times d$ 矩阵。旧样本同时穿过特征提取器和分类头，最后的准确率只能看到路径的终点。

**一个自检问题。** 保持 $e$ 和 $W$ 的旧行不变，只给 $W$ 追加一行。旧类的 logits、softmax 概率和最终预测中，哪些一定不变？旧行与特征的点积保持原值，但 softmax 分母多出一项，得分最高的类别也可能更换。

**延伸阅读**　[理解二阶曲率一](https://github.com/zuti666/zuti666.github.io/blob/729cf83a7a5dc0b923dcdab7f43521691f1600af/_posts/math/2025-9-12-%20%E7%90%86%E8%A7%A3%E4%BA%8C%E9%98%B6%E6%9B%B2%E7%8E%871%20%E6%95%B0%E6%8D%AE%20%E6%A8%A1%E5%9E%8B%E4%B8%8E%E6%B1%82%E5%AF%BC.md) · [总体、样本与统计量](https://github.com/zuti666/MathBase/blob/5303ea341e99448d40757396f7a58dbc9547bd7d/%E6%95%B0%E7%90%86%E7%BB%9F%E8%AE%A1%E4%B8%80%201.1%20%E5%9F%BA%E6%9C%AC%E6%A6%82%E5%BF%B5.md) · [自动微分与计算图](https://github.com/zuti666/Data-Science-Notes/blob/302b3041f256192347795fc615a21b100c912bf8/8.deep-learning/PyTorch_beginner/60%E5%88%86%E9%92%9F%E5%85%A5%E9%97%A8PyTorch-2.AUTOGRAD.ipynb) · [一元微分与 Taylor 公式](https://github.com/zuti666/MathBase/blob/5303ea341e99448d40757396f7a58dbc9547bd7d/%E9%AB%98%E7%AD%89%E6%95%B0%E5%AD%A62%20%E4%B8%80%E5%85%83%E5%87%BD%E6%95%B0%E5%BE%AE%E5%88%86%E5%AD%A6.md)

## 02　交叉熵、KL 与 softmax 的局部几何

二阶曲率二 · M04 M05 M07 C07

当蒸馏损失下降时，究竟是学生接近了教师，还是两者一起变化？要回答这个问题，需要先明确哪一个分布保持固定。

### 相同的导数需要什么条件

对目标分布 $y$ 和正概率预测 $p$，采用自然对数，约定 $0\log 0=0$。拆开对数比值可得

$$
D_{\mathrm{KL}}(y\|p)=\sum_k y_k\log y_k-\sum_k y_k\log p_k
=\mathrm{CE}(y,p)-H(y).
$$

固定 $y$ 后，交叉熵与正向 KL 对学生参数的导数相同。若 $y$ 是独热标签，熵为零，两者数值也相等。若目标分支同时参与求导，熵项一般不能丢掉。方向也不能随意交换，独热标签的零概率可使反向 KL 发散。

### 为什么 Hessian 中会出现协方差

由 $\ell(z)=\log\sum_j \exp z_j-y^\top z$，先求一次导数，再对 $p$ 求导，有

$$
\nabla_z\ell=p-y,\qquad
C=\nabla_z^2\ell=\operatorname{diag}(p)-pp^\top.
$$

取类别随机变量 $Y\sim p$，则 $a^\top Ca=\operatorname{Var}(a_Y)\ge0$。统一平移全部 logits 不会改变概率，对应 $C\mathbf 1=0$。这是后续矩阵向量积实现的一个单元测试。

**蒸馏中的类别映射。** 教师和学生都输出 $(0.9,0.1)$，但教师按“猫、狗”排序，学生按“狗、猫”排序。直接比较数组时 KL 为零。按类别对齐后，学生分布变成 $(0.1,0.9)$，正向 KL 为 $0.8\log 9$。相同的向量可以代表相反的偏好。

**延伸阅读**　[二阶曲率二 KL损失与CE损失一](https://github.com/zuti666/zuti666.github.io/blob/729cf83a7a5dc0b923dcdab7f43521691f1600af/_posts/math/2025-9-12-%20%E7%90%86%E8%A7%A3%E4%BA%8C%E9%98%B6%E6%9B%B2%E7%8E%872%20KL%E6%8D%9F%E5%A4%B1%E4%B8%8ECE%E6%8D%9F%E5%A4%B1md.md) · [Generalized linear model GLM——Exponential distribution family](https://github.com/zuti666/zuti666.github.io/blob/729cf83a7a5dc0b923dcdab7f43521691f1600af/_posts/math/2022-10-01-%20%E5%B9%BF%E4%B9%89%E7%BA%BF%E6%80%A7%E6%A8%A1%E5%9E%8BGLM.md) · [Gibbs distribution](https://github.com/zuti666/zuti666.github.io/blob/729cf83a7a5dc0b923dcdab7f43521691f1600af/_posts/math/2025-5-27-%20Gibbs%20distribution.md) · [广义线性模型](https://github.com/zuti666/MathBase/blob/5303ea341e99448d40757396f7a58dbc9547bd7d/%E7%9F%A5%E8%AF%86%E6%89%A9%E5%B1%953%20%E5%B9%BF%E4%B9%89%E7%BA%BF%E6%80%A7%E6%A8%A1%E5%9E%8B.md)

## 03　权重空间中的 Taylor 余项与谱范数

二阶曲率三 · M03 M06 M09 M15 M17 C04

要预测一次更新的效果，需要区分更新的方向、实际长度和沿途曲率。设损失在所讨论的线段附近二阶连续可微，$g=\nabla L(\theta)$，$H=\nabla^2 L$。

### 先固定半径，再谈最陡方向

由 Cauchy–Schwarz 不等式，非零梯度下

$$
\underset{\|d\|_2\le r}{\arg\min}\ g^\top d=-r\frac{g}{\|g\|_2}.
$$

取正学习率 $\eta$，普通梯度下降步是 $-\eta g$，长度是 $\eta\|g\|_2$。对于小批量 SGD，这里的 $g$ 取当前小批量的梯度。仅当 $r=\eta\|g\|_2$ 时，非零梯度下的两步才重合。若 $g=0$，所有可行方向的一阶预测都为零，需要考察更高阶信息。

### 把一阶误差写成可检验的对象

沿 $\phi(t)=L(\theta+td)$ 两次使用微积分基本定理，得到精确等式

$$
R(d)=L(\theta+d)-L(\theta)-g^\top d
=\int_0^1(1-t)d^\top H(\theta+td)d\,dt.
$$

如果整条线段上 $\|H\|_2\le K$，则 $|R(d)|\le K\|d\|_2^2/2$。只测 $H(\theta)$ 不足以给有限步长提供这个上界。若 Hessian 在路径上是 $\rho$-Lipschitz，则二阶 Taylor 截断误差至多为 $\rho\|d\|_2^3/6$。

### 最大特征值和谱范数

取乘幂法练习中的矩阵

$$
A=\begin{bmatrix}-2&-1&-1\\-1&-2.2&-1\\-1&-1&2.1\end{bmatrix}.
$$

重算特征值得 $-3.463703$、$-1.096197$、$2.459901$（近似）。所以 $\lambda_{\max}(A)\approx2.46$，而 $\|A\|_2\approx3.46$。一般实对称矩阵满足

$$
\max_{\|v\|=1}v^\top Av=\lambda_{\max}(A),\qquad
\max_{\|v\|=1}|v^\top Av|=\max_i|\lambda_i(A)|.
$$

**为什么要取绝对值？** 沿最负特征值的单位特征向量，二次型约为 $-3.46$。用 $2.46$ 控制二次型的绝对值就会低估误差。这是一个矩阵反例，具体模型的谱仍由它的损失和参数决定。

**延伸阅读**　[二阶曲率三 权重二阶泰勒展开](https://github.com/zuti666/zuti666.github.io/blob/729cf83a7a5dc0b923dcdab7f43521691f1600af/_posts/math/2025-9-12-%20%E7%90%86%E8%A7%A3%E4%BA%8C%E9%98%B6%E6%9B%B2%E7%8E%873%20%E6%9D%83%E9%87%8D%20%E4%BA%8C%E9%98%B6%E6%B3%B0%E5%8B%92%E5%B1%95%E5%BC%80.md) · [二次型与合同变换](https://github.com/zuti666/MathBase/blob/5303ea341e99448d40757396f7a58dbc9547bd7d/%E9%AB%98%E7%AD%89%E4%BB%A3%E6%95%B0%205%20%20%E4%BA%8C%E6%AC%A1%E5%9E%8B.md) · [幂法与谱半径](https://github.com/zuti666/numerical-analysis-method/blob/361aa0638ef8ea0197d10f49b3bba41412010f5f/1%E7%9F%A9%E9%98%B5%E7%89%B9%E5%BE%81%E9%87%8F/5%E7%9F%A9%E9%98%B5%E7%89%B9%E5%BE%81%E5%80%BC%E5%92%8C%E7%89%B9%E5%BE%81%E5%90%91%E9%87%8F/%E4%B9%98%E5%B9%82%E6%B3%95/ChengMi.m) · [正定二次型的最速下降](https://github.com/zuti666/Optimization_Algorithm/blob/eff382cf092ebe7e669d6f8a0fcbe5e1b4816df3/2%E6%97%A0%E7%BA%A6%E6%9D%9F%E6%9C%80%E4%BC%98%E5%8C%96%E6%96%B9%E6%B3%95/1%E6%9C%80%E9%80%9F%E4%B8%8B%E9%99%8D%E6%B3%95/GDMin.m)

## 04　从 logits 到参数，GGN 遗漏了哪一项

二阶曲率四 · M04 M05 M06 M07 M08 M15 C05

在 logits 上交叉熵是凸的，但神经网络参数上的 Hessian 可以不定。中间发生了什么？

### 对一阶链式法则再求导

记 $J=\partial z/\partial\theta$，$r=p-y$，$C=\operatorname{diag}(p)-pp^\top$。对 $J^\top r$ 用乘积法则，得到逐样本分解

$$
H_\theta=J^\top C J+\sum_k r_k\nabla_\theta^2 z_k.
$$

第一项是以 logits 为中间变量的广义 Gauss–Newton 矩阵。它描述在当前点线性化模型后，输出损失贡献的曲率。第二项来自模型映射自身的二阶变化。若 logits 对所选参数仿射，第二项严格为零。

### 一个驻点反例

令二元模型的单一 logit 为 $z(\theta)=\theta^2$，标签为 1，损失为 $\log(1+\exp(-z))$。在 $\theta=0$，预测概率为 $1/2$，而 $J=0$。于是

$$
\nabla_\theta\ell=0,\qquad G_{\mathrm{GN}}=0,\qquad
\nabla_\theta^2\ell=2(1/2-1)=-1.
$$

参数驻点不蕴含逐样本残差很小。即使各个样本都有非零梯度，批次内相消也会产生驻点。

**一个边界情形。** 只对固定特征上的线性分类头求导时，logits 对分类头仿射，故所有方向都有 $Hv=J^\top CJv$。若把分类头写成两个低秩因子的乘积并同时更新它们，映射就不再对这组联合参数仿射。下一篇会给出相应的混合二阶项。

**延伸阅读**　[二阶曲率4 二阶泰勒展开 logit空间 - 概率空间 - 损失函数](https://github.com/zuti666/zuti666.github.io/blob/729cf83a7a5dc0b923dcdab7f43521691f1600af/_posts/math/2025-9-12-%20%E7%90%86%E8%A7%A3%E4%BA%8C%E9%98%B6%E6%9B%B2%E7%8E%874%20%20%E4%BA%8C%E9%98%B6%E6%B3%B0%E5%8B%92%E5%B1%95%E5%BC%80%20logit%E7%A9%BA%E9%97%B4-%E6%A6%82%E7%8E%87%E7%A9%BA%E9%97%B4-%E6%8D%9F%E5%A4%B1%E5%87%BD%E6%95%B0.md) · [Hessian Matrix  Analyse](https://github.com/zuti666/zuti666.github.io/blob/729cf83a7a5dc0b923dcdab7f43521691f1600af/_posts/LLM/Hessian%20Matrix%20%20Analyse.md) · [线性代数与矩阵微积分](https://github.com/zuti666/Data-Science-Notes/blob/302b3041f256192347795fc615a21b100c912bf8/0.math/1.CS229/markdown/1.CS229-LinearAlgebra.md) · [自动微分与计算图](https://github.com/zuti666/Data-Science-Notes/blob/302b3041f256192347795fc615a21b100c912bf8/8.deep-learning/PyTorch_beginner/60%E5%88%86%E9%92%9F%E5%85%A5%E9%97%A8PyTorch-2.AUTOGRAD.ipynb)

## 05　特征和分类头同时更新时的混合二阶项

二阶曲率五 · M04 M06 M08 C02 C03

冻结特征或冻结分类头分别做得很好，能否直接把两个效果相加？即使分类头是线性的，联合扰动仍会多出一项。

### 沿同一个标量路径求导

写 $e(t)=f_{\phi+tu}(x)$，$W(t)=W+tV$，$z(t)=W(t)e(t)$。记 $a=J_eu$、$b=D^2e[u,u]$，则

$$
z'(0)=Wa+Ve,\qquad z''(0)=Wb+2Va.
$$

因为求导时 $Ve(t)$ 和 $W(t)e'(t)$ 都会贡献 $Va$，故在二阶增量中，混合项系数是 1。设 $h=Wa+Ve$，有

$$
\Delta z=h+Va+\tfrac12 Wb+o(\|(u,V)\|^2).
$$

代回损失，写 $r=\nabla_z\ell$、$C=\nabla_z^2\ell$，保留二阶项。

$$
\Delta\ell=r^\top h+\tfrac12h^\top Ch+
r^\top Va+\tfrac12r^\top Wb+o(\|(u,V)\|^2).
$$

混合贡献有两个来源。一个是输出损失二次型中的 $(Ve)^\top CWa$，另一个是模型映射本身的 $r^\top Va$。在 LoRA 的双因子适配中也会看到这一结构。

**为什么系数是 1？** 令两个标量因子同时取 $1+t$，乘积严格等于 $1+2t+t^2$。若展开得到 $t^2/2$，则漏算了一次乘积求导。

**延伸阅读**　[理解二阶曲率5 二阶泰勒展开 特征空间-logit空间-概率空间-损失函数](https://github.com/zuti666/zuti666.github.io/blob/729cf83a7a5dc0b923dcdab7f43521691f1600af/_posts/math/2025-9-13-%20%E7%90%86%E8%A7%A3%E4%BA%8C%E9%98%B6%E6%9B%B2%E7%8E%875%20%E4%BA%8C%E9%98%B6%E6%B3%B0%E5%8B%92%E5%B1%95%E5%BC%80%20%E7%89%B9%E5%BE%81%E7%A9%BA%E9%97%B4-logit%E7%A9%BA%E9%97%B4-%E6%A6%82%E7%8E%87%E7%A9%BA%E9%97%B4-%E6%8D%9F%E5%A4%B1%E5%87%BD%E6%95%B0.md) · [理解二阶曲率一](https://github.com/zuti666/zuti666.github.io/blob/729cf83a7a5dc0b923dcdab7f43521691f1600af/_posts/math/2025-9-12-%20%E7%90%86%E8%A7%A3%E4%BA%8C%E9%98%B6%E6%9B%B2%E7%8E%871%20%E6%95%B0%E6%8D%AE%20%E6%A8%A1%E5%9E%8B%E4%B8%8E%E6%B1%82%E5%AF%BC.md) · [二阶曲率三 权重二阶泰勒展开](https://github.com/zuti666/zuti666.github.io/blob/729cf83a7a5dc0b923dcdab7f43521691f1600af/_posts/math/2025-9-12-%20%E7%90%86%E8%A7%A3%E4%BA%8C%E9%98%B6%E6%9B%B2%E7%8E%873%20%E6%9D%83%E9%87%8D%20%E4%BA%8C%E9%98%B6%E6%B3%B0%E5%8B%92%E5%B1%95%E5%BC%80.md) · [一元微分与 Taylor 公式](https://github.com/zuti666/MathBase/blob/5303ea341e99448d40757396f7a58dbc9547bd7d/%E9%AB%98%E7%AD%89%E6%95%B0%E5%AD%A62%20%E4%B8%80%E5%85%83%E5%87%BD%E6%95%B0%E5%BE%AE%E5%88%86%E5%AD%A6.md)

## 06　从 score 到 Fisher，再到历史保护

Fisher 一 · M01 M02 M05 M07 M14 C05

Fisher 的期望是对谁取的？这是从统计估计走向 EWC 时最容易被省略的条件。

### 两个不同的零均值

固定输入 $x$，令 $s_\theta(y)=\nabla_\theta\log p_\theta(y|x)$。若支持集固定且可交换微分和求和，模型分布下

$$
\mathbb E_{Y\sim p_\theta}s_\theta(Y)
=\sum_y\nabla_\theta p_\theta(y|x)=0.
$$

这个结论对满足条件的每个参数都成立。另一种情形是样本对数似然在可微内点极大值处导数为零。后者涉及观测数据和特定估计值，不能拿来证明前者。

在相应正则条件下，再求一次导数，可得信息等式

$$
F_x=\mathbb E_{Y\sim p_\theta(\cdot|x)}[ss^\top]
=-\mathbb E_{Y\sim p_\theta(\cdot|x)}[\nabla_\theta^2\log p_\theta(Y|x)].
$$

右侧先对给定标签的对数似然求二阶导数，再按当前模型的标签概率平均。对于相邻的预测分布，固定左侧，在共同支持和上述正则条件下，

$$
D_{\mathrm{KL}}(p_\theta\|p_{\theta+d})=
\tfrac12 d^\top F_xd+o(\|d\|^2).
$$

### 保护矩阵到底保护什么

EWC 常用历史参考点 $\theta_*$ 与重要性估计 $\Omega$ 构造惩罚 $\lambda(\theta-\theta_*)^\top\Omega(\theta-\theta_*)/2$。对角估计可以有零项，通常只能保证半正定。若想解释成 Laplace 后验精度，还须计入先验精度，区分损失求和与求平均，说明近似的是哪一个 Hessian。

**零惩罚说明了什么？** 若 $\Omega=\operatorname{diag}(1,0)$，位移 $(0,a)^\top$ 的惩罚恒为零。仅凭这个二次项，无法得出旧任务损失沿第二个坐标也保持不变。

**延伸阅读**　[Fisher 信息矩阵 1](https://github.com/zuti666/zuti666.github.io/blob/729cf83a7a5dc0b923dcdab7f43521691f1600af/_posts/math/2025-3-30-%20Finsher%E4%BF%A1%E6%81%AF%E7%9F%A9%E9%98%B5.md) · [充分统计量与完备性](https://github.com/zuti666/MathBase/blob/5303ea341e99448d40757396f7a58dbc9547bd7d/%E6%95%B0%E7%90%86%E7%BB%9F%E8%AE%A1%E4%B8%80%201.2%20%E5%85%85%E5%88%86%E7%BB%9F%E8%AE%A1%E9%87%8F%E4%B8%8E%E5%AE%8C%E5%A4%87%E7%BB%9F%E8%AE%A1%E9%87%8F.md) · [参数估计与假设检验](https://github.com/zuti666/MathBase/blob/5303ea341e99448d40757396f7a58dbc9547bd7d/%E6%95%B0%E7%90%86%E7%BB%9F%E8%AE%A1%E4%BA%8C%E5%8F%82%E6%95%B0%E4%BC%B0%E8%AE%A1%E4%B8%8E%E5%81%87%E8%AE%BE%E6%A3%80%E9%AA%8C.md) · [贝叶斯估计与决策](https://github.com/zuti666/MathBase/blob/5303ea341e99448d40757396f7a58dbc9547bd7d/%E6%95%B0%E7%90%86%E7%BB%9F%E8%AE%A1%E5%9B%9B%E8%B4%9D%E5%8F%B6%E6%96%AF%E4%BC%B0%E8%AE%A1.md)

## 07　模型 Fisher、经验 Fisher 与批梯度代理

Fisher 二 · M02 M05 M07 M09 C05

同一模型、同一输入、同一个参数点上，三种常被称作 Fisher 的量也可能给出不同判断。先标明标签来源与平均顺序。

### 在什么条件下等于 GGN

对于 softmax 分类负对数似然，固定 $x$ 并从当前模型抽取类别 $Y$。记 $\mathbf e_Y$ 为独热向量。逐样本梯度是 $J^\top(p-\mathbf e_Y)$，其中 $\mathbb E[\mathbf e_Y]=p$ 且 $\operatorname{Cov}(\mathbf e_Y)=C$。第 04 篇中模型二阶项的系数在这个期望下为零。于是

$$
F_x=J^\top C J=\mathbb E_{Y\sim p_\theta(\cdot|x)}[\nabla_\theta^2\ell(x,Y)],
\qquad F_{\mathrm{model}}=\mathbb E_x[F_x].
$$

最后一项对指定的输入分布取平均，等于同一分布、同一参数坐标下以 logits 为中间变量的 GGN。实际观测到的标签未必服从当前模型的预测分布。

### 为什么批平均会丢失信息

对固定批次中的**观测标签**，令 $g_i$ 为逐样本负对数似然梯度，$\bar g=n^{-1}\sum_i g_i$。经验 Fisher 先取外积再平均。批梯度代理先平均再取外积。用 $1/n$ 归一化二阶中心矩，得到

$$
F_{\mathrm{emp}}=\frac1n\sum_i g_i g_i^\top
=\underbrace{\bar g\bar g^\top}_{F_{\mathrm{batch}}}+
\frac1n\sum_i(g_i-\bar g)(g_i-\bar g)^\top.
$$

取迹后，平均平方范数比均值的平方范数多出一个非负的离散度项。取 $g_1=v$、$g_2=-v\ne0$，两者分别为 $\|v\|^2$ 与 0。

### 一个参数，四个不同的数

令二分类中类别 1 的概率为 $p=\sigma(z(t))$，其中 $z(t)=\log 4+t+t^2$。在 $t=0$ 处，$p=0.8$、$z'=1$、$z''=2$。同一输入的两条观测标签分别是 0 和 1。对标签 $y$，有

$$
g_y=(p-y)z',\qquad H_y=p(1-p)(z')^2+(p-y)z''.
$$

- **模型 Fisher 与 GGN** 都是 $0.8\times0.2=0.16$。模型给标签 0、1 的概率分别是 0.2、0.8。
- **经验 Fisher** 给两条观测各一半权重，得到 $(0.8^2+(-0.2)^2)/2=0.34$。
- **批梯度代理** 先把梯度平均成 $0.3$，再平方得到 $0.09$。与经验 Fisher 相差 $0.25$。
- **观测损失的平均 Hessian** 为 $(1.76-0.24)/2=0.76$。若改用模型的标签概率加权，则 $0.2\times1.76+0.8\times(-0.24)=0.16$，恰好回到第 06 篇的信息等式。

### 不显式构造 Fisher 的乘法

计算 $F_x v$ 时先用 JVP 得 $a=Jv$，再利用

$$
b=Ca=p\odot a-p(p^\top a),\qquad F_xv=J^\top b.
$$

最后一步可用 VJP 完成。中间的 $Ca$ 可以单独验算。令 $p=(1/2,1/2)^\top$，则 $C\mathbf 1=0$，而 $C(1,0)^\top=(1/4,-1/4)^\top$。只检查最终结果有时会漏掉错误，因为左乘 $J^\top$ 可能恰好把中间误差消掉。

**延伸阅读**　[Fisher 信息矩阵 2](https://github.com/zuti666/zuti666.github.io/blob/729cf83a7a5dc0b923dcdab7f43521691f1600af/_posts/math/2025-9-13-%20Finsher%E4%BF%A1%E6%81%AF%E7%9F%A9%E9%98%B52.md) · [Fisher 信息矩阵 1](https://github.com/zuti666/zuti666.github.io/blob/729cf83a7a5dc0b923dcdab7f43521691f1600af/_posts/math/2025-3-30-%20Finsher%E4%BF%A1%E6%81%AF%E7%9F%A9%E9%98%B5.md) · [二阶曲率4 二阶泰勒展开 logit空间 - 概率空间 - 损失函数](https://github.com/zuti666/zuti666.github.io/blob/729cf83a7a5dc0b923dcdab7f43521691f1600af/_posts/math/2025-9-12-%20%E7%90%86%E8%A7%A3%E4%BA%8C%E9%98%B6%E6%9B%B2%E7%8E%874%20%20%E4%BA%8C%E9%98%B6%E6%B3%B0%E5%8B%92%E5%B1%95%E5%BC%80%20logit%E7%A9%BA%E9%97%B4-%E6%A6%82%E7%8E%87%E7%A9%BA%E9%97%B4-%E6%8D%9F%E5%A4%B1%E5%87%BD%E6%95%B0.md) · [概率论与协方差](https://github.com/zuti666/Data-Science-Notes/blob/302b3041f256192347795fc615a21b100c912bf8/0.math/1.CS229/markdown/2.CS229-Prob.md)

## 08　从乘幂法到 HVP，估计的到底是哪一种曲率

数值分析与优化 · M03 M06 M09 M15 M16 M17 C04

一段程序输出“最大特征值”时，它保留了符号吗？乘幂法可以用绝对值最大的分量做带符号的归一化。若唯一模最大的特征值为负，方向可以稳定，估计值仍为负。只取向量长度就会丢掉这个信息。

### 从显式矩阵到算子

给定实对称 Hessian $H$，若初始向量在主特征方向上有非零投影，且最大模特征值严格占优，则重复施加 $H$ 后该方向将主导迭代。Rayleigh 商 $v^\top Hv/(v^\top v)$ 保留符号。Lanczos 方法则可以从投影矩阵的两端分别估计最大、最小代数特征值。

**残差小就找到谱的端点了吗？** 取单位向量 $v$ 和近似特征值 $\mu$。把 $v$ 在正交特征基下展开，可得

$$
\min_i|\lambda_i-\mu|\le\|Hv-\mu v\|_2.
$$

因此小残差保证附近有某个特征值。取 $H=\operatorname{diag}(-5,1,3)$ 和 $v=(0,1,0)^\top$，令 $\mu=1$，残差恰为零，但 1 既非最大代数特征值，也非最大模特征值。以这个 $v$ 开始的迭代看不到另两个方向。

在深度网络上，常能求得 $Hv$，但无法存下 $H$。固定 $v$，令 $g=\nabla L$，则对光滑目标有

$$
Hv=\nabla_\theta(g^\top v)
\approx\frac{g(\theta+\delta v)-g(\theta-\delta v)}{2\delta}.
$$

左右两侧重用同一批次、随机掩码与模型状态。改变 $\delta$，将中心差分与自动微分 HVP 比较。过小的 $\delta$ 会放大相消误差。若令 $v$ 随参数一起求导，会引入额外项。

### 一条容易混淆的连接

Newton 求根使用方程的 Jacobian。令方程为 $g(\theta)=0$，才得到优化中的 Hessian 线性系统。Broyden 与 BFGS 都利用割线信息，但约束和更新对象不同。求得一个驻点不保证找到了极小值。线搜索回答沿既定方向走多远，邻域探测半径回答在哪里取样。

**一个精确算例。** 对 $L(\theta)=\theta^\top H\theta/2$ 和上面的对称矩阵，梯度是 $H\theta$。在精确算术下，任意非零 $\delta$ 的中心差分都等于 $Hv$。这个恒等式检验矩阵向量积，无法证明某个方向达到了最大曲率。

**延伸阅读**　[幂法与谱半径](https://github.com/zuti666/numerical-analysis-method/blob/361aa0638ef8ea0197d10f49b3bba41412010f5f/1%E7%9F%A9%E9%98%B5%E7%89%B9%E5%BE%81%E9%87%8F/5%E7%9F%A9%E9%98%B5%E7%89%B9%E5%BE%81%E5%80%BC%E5%92%8C%E7%89%B9%E5%BE%81%E5%90%91%E9%87%8F/%E4%B9%98%E5%B9%82%E6%B3%95/ChengMi.m) · [谱条件数](https://github.com/zuti666/numerical-analysis-method/blob/361aa0638ef8ea0197d10f49b3bba41412010f5f/1%E7%9F%A9%E9%98%B5%E7%89%B9%E5%BE%81%E9%87%8F/4%E7%9F%A9%E9%98%B5%E7%9A%84%E6%9D%A1%E4%BB%B6%E6%95%B0/PuTiaoJianShu.m) · [BFGS 拟 Newton 更新](https://github.com/zuti666/Optimization_Algorithm/blob/eff382cf092ebe7e669d6f8a0fcbe5e1b4816df3/2%E6%97%A0%E7%BA%A6%E6%9D%9F%E6%9C%80%E4%BC%98%E5%8C%96%E6%96%B9%E6%B3%95/4%E6%8B%9F%E7%89%9B%E9%A1%BF%E6%B3%95/BFGS.m) · [求根中的 Newton 法](https://github.com/zuti666/numerical-analysis-method/blob/361aa0638ef8ea0197d10f49b3bba41412010f5f/6%E9%9D%9E%E7%BA%BF%E6%80%A7%E6%96%B9%E7%A8%8B%E7%9A%84%E6%95%B0%E5%80%BC%E6%96%B9%E6%B3%95/%E7%89%9B%E9%A1%BF%E8%BF%AD%E4%BB%A3%E6%B3%95/Newton.m) · [Broyden 与非线性系统](https://github.com/zuti666/numerical-analysis-method/blob/361aa0638ef8ea0197d10f49b3bba41412010f5f/7%E9%9D%9E%E7%BA%BF%E6%80%A7%E6%96%B9%E7%A8%8B%E7%BB%84/Broyden%E6%B3%95/Broyden2.m) · [Hessian Matrix  Analyse](https://github.com/zuti666/zuti666.github.io/blob/729cf83a7a5dc0b923dcdab7f43521691f1600af/_posts/LLM/Hessian%20Matrix%20%20Analyse.md) · [数学基础总结](https://github.com/zuti666/zuti666.github.io/blob/729cf83a7a5dc0b923dcdab7f43521691f1600af/_posts/LLM/%E6%95%B0%E5%AD%A6%E5%9F%BA%E7%A1%80%E6%80%BB%E7%BB%93.md)

## 09　LoRA 限制了秩，为什么仍会改变优化几何

参数化 · M03 M04 M06 M08 M10 C03 C04

以 $W=W_0+sBA$ 为例。缩放 $s$ 固定，适配矩阵的秩不超过内部维数 $r$。这句话不限制非零奇异值有多大，也没有唯一确定两个因子。

### 两个等价起点

对任意可逆 $Q$，$(BQ)(Q^{-1}A)=BA$。在损失仅通过 $W$ 依赖两个因子的条件下，记 $G=\nabla_W L$。链式法则给出

$$
g_A=sB^\top G,\qquad g_B=sGA^\top .
$$

设两因子同步采用相同学习率做普通 SGD。保留一阶项可得

$$
\delta W=-\eta s^2(BB^\top G+GA^\top A)+O(\eta^2).
$$

在 $B=0$ 处，$g_A=0$，非零因子 $A$ 已经通过 $GA^\top A$ 决定首步。将 $A$ 乘以标量 $c$，首步有效位移乘以 $c^2$。两因子均非零后，两个方向分量的相对权重也可能变化。

### 同样的长度，不同的方向

令 $w=ba$、$L=w^2/2$、$a=c$、$b=1/c$。初始 $w=1$，同步更新得到 $w'=1-\eta(c^2+c^{-2})+\eta^2$。在 $\eta=0.1$ 时，$c=1$ 与 $c=2$ 分别得到 $0.81$ 和 $0.585$。由此排除“相同预测必然带来相同因子 SGD 轨迹”的全称判断。

标量例子主要显示步长差异。再取 $s=1$、$W_0=0$、$B=(1/c,0)^\top$、$A=(c,0)$，损失为 $\|BA-T\|_F^2/2$。直接展开一次同步更新可得

$$
T=\begin{bmatrix}1&-1\\-1&0\end{bmatrix},
\qquad \Delta(BA)=\begin{bmatrix}0&-\eta/c^2\\-\eta c^2&\eta^2\end{bmatrix}.
$$

取 $\eta=0.1$。当 $c=2$ 和 $c=1/2$ 时，两次位移互为转置，Frobenius 范数均约为 $0.401$，方向余弦却只有约 $0.125$。由于目标矩阵对称，两次更新后的损失仍然相等。方向不同能否影响任务表现，还取决于损失的几何结构。

**换一个输入分布会怎样？** 上面的损失把两列误差等权相加。若目标分布只出现 $x=(1,0)^\top$，则平方损失 $\|(BA-T)x\|_2^2/2$ 只看第一列。更新后两种分解对应的损失分别为 $(1-0.4)^2/2=0.18$ 和 $(1-0.025)^2/2\approx0.4753$。训练目标取值相同，换到这个分布上的风险就可以不同。

**延伸阅读**　[Rethink Optimizer · LoRA 与随机扰动](https://github.com/zuti666/zuti666.github.io/blob/729cf83a7a5dc0b923dcdab7f43521691f1600af/_posts/ContinualLearning/2025-3-10-ContinualLearning%206%20Rethink%20Optimer.md) · [Continual Learning  7 SAM-LoRA](https://github.com/zuti666/zuti666.github.io/blob/729cf83a7a5dc0b923dcdab7f43521691f1600af/_posts/ContinualLearning/2025-5-3-ContinualLearning%206%20Rethink%20SAM-LoRA.md) · [Paper Reading 16 LLM finetuning and forgetting - 5 Orthogonal subspace](https://github.com/zuti666/zuti666.github.io/blob/729cf83a7a5dc0b923dcdab7f43521691f1600af/_posts/LLM/2025-1-8-Paper%20Reading%20Note%2018%20%20LLM%20fintuning%20and%20forgetting-5%20Orthogonal%20subspace.md) · [二阶曲率三 权重二阶泰勒展开](https://github.com/zuti666/zuti666.github.io/blob/729cf83a7a5dc0b923dcdab7f43521691f1600af/_posts/math/2025-9-12-%20%E7%90%86%E8%A7%A3%E4%BA%8C%E9%98%B6%E6%9B%B2%E7%8E%873%20%E6%9D%83%E9%87%8D%20%E4%BA%8C%E9%98%B6%E6%B3%B0%E5%8B%92%E5%B1%95%E5%BC%80.md) · [线性变换与谱](https://github.com/zuti666/MathBase/blob/5303ea341e99448d40757396f7a58dbc9547bd7d/%E9%AB%98%E7%AD%89%E4%BB%A3%E6%95%B07%20%20%E7%BA%BF%E6%80%A7%E5%8F%98%E6%8D%A2.md) · [奇异值分解与线性求解](https://github.com/zuti666/numerical-analysis-method/blob/361aa0638ef8ea0197d10f49b3bba41412010f5f/5%E7%BA%BF%E6%80%A7%E6%96%B9%E7%A8%8B%E7%BB%84%E6%B1%82%E8%A7%A3/%E5%A5%87%E5%BC%82%E5%80%BC%E5%88%86%E8%A7%A3%E6%B3%95/li6_11.m)

## 10　从沿途梯度能量到持续学习中的历史保护

Fisher 与持续学习 · M02 M06 M07 M10 M19 C05

两次训练可以抵达同一个终点，却在途中经历完全不同的损失。只关心最后的旧任务损失时，连接两个端点的直线就足够。若要约束中途的每一次变化，还需要知道实际经过了哪些位置。

### 哪一步引入了 Fisher

固定一批旧任务样本，令 $L$ 为它们的平均负对数似然，并假设它在所讨论的区域内连续可微。由第 07 篇的二阶矩分解，$\|\nabla L(u)\|_2^2\le\operatorname{tr}F_{\mathrm{emp}}(u)$。沿两端点间的线段 $u_t=\theta+td$ 积分，由 Cauchy–Schwarz 不等式得到

$$
|L(\theta+d)-L(\theta)|
\le \|d\|_2 \int_0^1\sqrt{\operatorname{tr}F_{\mathrm{emp}}(u_t)}\,dt.
$$

令 $\mathcal R$ 为以 $\theta$ 为中心、半径 $r$ 的闭球内经验 Fisher 迹的有限上确界。若 $\|d\|_2\le r$，则整条线段都在球内，故 $|L(\theta+d)-L(\theta)|^2\le r^2\mathcal R$。这个端点界允许实际训练曾经离开球。有限个采样点的最大值一般只能给出 $\mathcal R$ 的下界。

### 实际轨迹可能绕远

令 $\gamma$ 为连接同一对端点的分段连续可微曲线。沿它累计损失的绝对变化，得到

$$
\int_0^1 |(L\circ\gamma)'(t)|\,dt
\le \int_0^1 \|\gamma'(t)\|_2
\sqrt{\operatorname{tr}F_{\mathrm{emp}}(\gamma(t))}\,dt.
$$

若整条轨迹留在球内，右侧至多为弧长乘以 $\sqrt{\mathcal R}$。弧长可能远大于端点距离。例如，沿 $L(u)=u^2/2$ 从 0 走到 2 再回到 0，端点损失差为零，途中最高损失为 2，累计绝对变化为 4。损失界本身也无法直接给出准确率下降量。

### 三个不能直接替换的量

逐样本梯度的平均平方范数、批平均梯度的平方范数和批平均梯度的范数是三个对象。后两项单独排序时次序相同。若 $L$ 二阶连续可微，$H=\nabla^2 L$ 且 $\bar g=\nabla L\ne 0$，后两项的梯度分别为 $2H\bar g$ 与 $H\bar g/\|\bar g\|_2$。与任务损失加权求和时，系数不会自动匹配。换用模型 Fisher 也需另行论证，因为上面的不等式对观测标签成立。

**延伸阅读**　[Fisher 信息矩阵 1](https://github.com/zuti666/zuti666.github.io/blob/729cf83a7a5dc0b923dcdab7f43521691f1600af/_posts/math/2025-3-30-%20Finsher%E4%BF%A1%E6%81%AF%E7%9F%A9%E9%98%B5.md) · [Fisher 信息矩阵 2](https://github.com/zuti666/zuti666.github.io/blob/729cf83a7a5dc0b923dcdab7f43521691f1600af/_posts/math/2025-9-13-%20Finsher%E4%BF%A1%E6%81%AF%E7%9F%A9%E9%98%B52.md) · [From Begin Math · PAC-Bayes](https://github.com/zuti666/zuti666.github.io/blob/729cf83a7a5dc0b923dcdab7f43521691f1600af/_posts/ContinualLearning/2025-5-15-ContinualLearning%208%20From%20Begin%20Math.md) · [一元积分](https://github.com/zuti666/MathBase/blob/5303ea341e99448d40757396f7a58dbc9547bd7d/%E9%AB%98%E7%AD%89%E6%95%B0%E5%AD%A63%20%E4%B8%80%E5%85%83%E5%87%BD%E6%95%B0%E7%A7%AF%E5%88%86%E5%AD%A6.md) · [复合 Simpson 求积](https://github.com/zuti666/numerical-analysis-method/blob/361aa0638ef8ea0197d10f49b3bba41412010f5f/7%E9%9D%9E%E7%BA%BF%E6%80%A7%E6%96%B9%E7%A8%8B%E7%BB%84/8%E6%95%B0%E5%80%BC%E7%A7%AF%E5%88%86/%E5%A4%8D%E5%90%88%E8%BE%9B%E6%99%AE%E6%A3%AE%E6%B1%82%E7%A7%AF/Simpson.m) · [Romberg 求积](https://github.com/zuti666/numerical-analysis-method/blob/361aa0638ef8ea0197d10f49b3bba41412010f5f/7%E9%9D%9E%E7%BA%BF%E6%80%A7%E6%96%B9%E7%A8%8B%E7%BB%84/8%E6%95%B0%E5%80%BC%E7%A7%AF%E5%88%86/%E9%BE%99%E8%B4%9D%E6%A0%BC%E6%B1%82%E7%A7%AF/romberg.m) · [数值积分](https://github.com/zuti666/Data-Science-Notes/blob/302b3041f256192347795fc615a21b100c912bf8/4.scipy/5.scipy-integrate.ipynb)

## 11　什么时候旧知识真的丢失了

分类与检索 · M11 M12 M14 M24 C01 C02 C06

假设一张旧图片的正确类别得分为 2.0，最强旧对手为 1.6。加入得分 2.1 的新类别后，预测发生翻转。所有旧分数都没有改变，这个例子已经足以否定“准确率降低必然意味着旧表示受损”。

### 固定分数，改变候选

对同一模型和相同旧样本，令 $A_R$ 为仅在旧类中预测的准确率，$A_F$ 为所有已见类上的准确率。在固定的全局并列次序下，全类预测正确必然蕴含受限预测正确，因此

$$
A_R-A_F=P(\text{correct in old set},\ \text{incorrect in full set}).
$$

若 $A_0$ 是相同旧样本、相同旧候选范围下的先前准确率，则总差可分成 $(A_0-A_R)+(A_R-A_F)$。后一项直接反映扩展候选的竞争。前一项可正可负，仍可能混合特征漂移与旧分类头变化。单看总差无法区分这两种来源。

### 固定候选，改变查询

在旧文档向量固定、采用点积评分时，单对正负文档的间隔变化为 $\Delta m=(q'-q)^\top(d^+-d^-)$。这给出从分类器问题到 QDC 的连接。取 $d^+=(1,0)^\top$ 和 $d^-=(0,1)^\top$。查询从 $(1,0.9)^\top$ 变到 $(0.9,1)^\top$，间隔从 $0.1$ 变到 $-0.1$，排序翻转。文档更多时，最强负例也可能更换，单对间隔不足以确定全库排序。

**先看获取。** 记 $a_{t,i}$ 为学完任务 $t$ 后对任务 $i$ 的准确率。均衡五分类中，两个模型的准确率分别从 20% 到 20%、从 90% 到 90%。两者的变化都是零，但第一个模型始终停留在随机猜测的期望水平。只看差值会丢掉首次学完时的表现 $a_{i,i}$。

**延伸阅读**　[Paper Reading Note2---SDC-ADC-LDC](https://github.com/zuti666/zuti666.github.io/blob/729cf83a7a5dc0b923dcdab7f43521691f1600af/_posts/ContinualLearning/2024-9-20-Paper%20Reading%20Note%202%20SDC-ADC-LDC.md) · [Paper Reading Note3---Continual Learning in Image Retrieval BCT](https://github.com/zuti666/zuti666.github.io/blob/729cf83a7a5dc0b923dcdab7f43521691f1600af/_posts/ContinualLearning/2024-9-27-Paper%20Reading%20Note%203%20%20Continual%20Learning%20in%20Image%20Retrieva%20BCT%28AI%29%20.md) · [Paper Reading 10 LLM- Continual Learning of Long Topic Sequences in Neural Information Retrieval](https://github.com/zuti666/zuti666.github.io/blob/729cf83a7a5dc0b923dcdab7f43521691f1600af/_posts/LLM/2024-12-1-Paper%20Reading%20Note%2010%20%20Continual%20Learning%20of%20Long%20Topic%20Sequences%20in%20Neural%20Information%20Retrieval%20.md) · [Paper Reading 11 LLM- Studying Catastrophic Forgetting in Neural  Ranking Models](https://github.com/zuti666/zuti666.github.io/blob/729cf83a7a5dc0b923dcdab7f43521691f1600af/_posts/LLM/2024-12-1-Paper%20Reading%20Note%2011%20Studying%20Catastrophic%20Forgetting%20in%20Neural%20%20Ranking%20Modelsl%20.md) · [Paper Reading 16 LLM finetuning and forgetting - 2 Probing Performance SEQ*](https://github.com/zuti666/zuti666.github.io/blob/729cf83a7a5dc0b923dcdab7f43521691f1600af/_posts/LLM/2025-1-6-Paper%20Reading%20Note%2016%20LLM%20fintuning%20and%20forgetting-2%20SEQ.md) · [理解二阶曲率5 二阶泰勒展开 特征空间-logit空间-概率空间-损失函数](https://github.com/zuti666/zuti666.github.io/blob/729cf83a7a5dc0b923dcdab7f43521691f1600af/_posts/math/2025-9-13-%20%E7%90%86%E8%A7%A3%E4%BA%8C%E9%98%B6%E6%9B%B2%E7%8E%875%20%E4%BA%8C%E9%98%B6%E6%B3%B0%E5%8B%92%E5%B1%95%E5%BC%80%20%E7%89%B9%E5%BE%81%E7%A9%BA%E9%97%B4-logit%E7%A9%BA%E9%97%B4-%E6%A6%82%E7%8E%87%E7%A9%BA%E9%97%B4-%E6%8D%9F%E5%A4%B1%E5%87%BD%E6%95%B0.md) · [距离与近邻检索](https://github.com/zuti666/Data-Science-Notes/blob/302b3041f256192347795fc615a21b100c912bf8/4.scipy/10.scipy-spatial.ipynb) · [特征缩放与 TF-IDF](https://github.com/zuti666/Data-Science-Notes/blob/302b3041f256192347795fc615a21b100c912bf8/9.feature-engineering/4.%E7%89%B9%E5%BE%81%E7%BC%A9%E6%94%BE%E7%9A%84%E6%95%88%E6%9E%9C%EF%BC%9A%E4%BB%8E%E8%AF%8D%E8%A2%8B%E5%88%B0_TF-IDF.ipynb)

## 12　从临时检索到可迁移的记忆

记忆与迁移 · M05 M10 M12 M14 C01 C07 C08

智能体读到昨天的完整解法后成功，是复制了答案、学会了程序，还是获得了额外推理时间？三种解释可能给出相同的任务分数。

### 提示多可靠才值得用

假设一条有用的提示能让成功率提高 10 个百分点，一条误导性提示会让成功率降低 20 个百分点。若有用提示的比例为 $p$，平均变化为 $10p-20(1-p)=30p-20$ 个百分点。即便六成提示有用，平均成功率仍下降 2 个百分点。只有当 $p>2/3$ 时，平均收益才为正。

这些数字是算例的假设。平均收益取决于提示有用的概率，也取决于一次错误的代价。即使平均收益为正，智能体也可能只是每次都读到了正确答案。

### 存下答案与学会规则

假设智能体昨天读到“钥匙放在最上面的抽屉里”。今天钥匙没动，重复这条提示就足以成功。明天换了房间，如何按顺序搜索、怎样避免反复打开同一抽屉，才是可能迁移的程序。若模型参数保持原样，缓存和外部信息也全部清空，先前的提示就没有通道继续影响同一输入下的预测分布。教师辅助下答对题目与学生独立作答也有类似区别。

### 多少次复用才值得

在成功率相同、单次成本稳定的简化设定中，写入成本为 $W>0$，基线单次成本为 $B$，启用记忆后单次成本为 $R$。严格节省要求 $N(B-R)>W$。当 $W=120,B=12,R=8$，第 30 次持平，第 31 次开始节省。若 $R\ge B$，不存在有限回收次数。

**有效期也会改变答案。** 如果规则只能使用 20 次就过期，基线花费 240，使用记忆反而花费 280。若成功率也发生变化，每次尝试的成本与每次成功的成本便是两个不同的量。

**延伸阅读**　[Paper Reading 7 LLM-RAG(Retrieval-Augmented Generation)-survey](https://github.com/zuti666/zuti666.github.io/blob/729cf83a7a5dc0b923dcdab7f43521691f1600af/_posts/LLM/2024-11-27-Paper%20Reading%20Note%207%20LLM%20%20RAG.md) · [Paper Reading 12 LLM-IR-Transformer Memory as a Differentiable Search Index(DSI)](https://github.com/zuti666/zuti666.github.io/blob/729cf83a7a5dc0b923dcdab7f43521691f1600af/_posts/LLM/2024-12-2-Paper%20Reading%20Note%2012%20Transformer%20Memory%20as%20a%20Differentiable%20Search%20Index%28DSI%29%20.md) · [Paper Reading 14 RAG- knnLM](https://github.com/zuti666/zuti666.github.io/blob/729cf83a7a5dc0b923dcdab7f43521691f1600af/_posts/LLM/2025-1-2-Paper%20Reading%20Note%2014%20%20RAG%20%E6%96%B9%E6%B3%95%E4%BB%8B%E7%BB%8D%20.md) · [Paper Reading 16 LLM finetuning and forgetting - 2 Probing Performance SEQ*](https://github.com/zuti666/zuti666.github.io/blob/729cf83a7a5dc0b923dcdab7f43521691f1600af/_posts/LLM/2025-1-6-Paper%20Reading%20Note%2016%20LLM%20fintuning%20and%20forgetting-2%20SEQ.md) · [参数估计与假设检验](https://github.com/zuti666/MathBase/blob/5303ea341e99448d40757396f7a58dbc9547bd7d/%E6%95%B0%E7%90%86%E7%BB%9F%E8%AE%A1%E4%BA%8C%E5%8F%82%E6%95%B0%E4%BC%B0%E8%AE%A1%E4%B8%8E%E5%81%87%E8%AE%BE%E6%A3%80%E9%AA%8C.md) · [贝叶斯估计与决策](https://github.com/zuti666/MathBase/blob/5303ea341e99448d40757396f7a58dbc9547bd7d/%E6%95%B0%E7%90%86%E7%BB%9F%E8%AE%A1%E5%9B%9B%E8%B4%9D%E5%8F%B6%E6%96%AF%E4%BC%B0%E8%AE%A1.md)

## 13　保留独立数学分支的理由

独立数学 · M13 M14 M16 M18 M19 M20 M21 M22 M23

建立联系需要一个清楚的共同对象。若两个研究方向只共享术语，就先放在各自的数学路径上。以下三条支线可以独立阅读。

### 代数中的可逆性

实数域中方阵可逆等价于行列式非零。在模 $m$ 的剩余类环中，行列式必须是单位，即 $\gcd(\det A,m)=1$。例如 $A=\operatorname{diag}(2,1)$ 在实数域上可逆，在模 6 意义下不可逆，因为 $(3,0)^\top$ 与零向量有相同的像。这个例子连接高等代数、初等数论和密码学课程中的模矩阵习题。它不提供持续学习的实证结论。

### 从插值到拟合

插值要求逐点通过指定数据，最小二乘拟合则允许残差。给定 $(0,0),(1,1),(2,0)$，二次插值多项式是 $2x-x^2$，常数最小二乘解为 $1/3$。两者在这三个点上表现如何，并不能决定谁在新样本上误差更小。

若关心某个目标分布上的平均平方误差，可以用来自该分布、独立于拟合过程的测试样本估计它，无须先指定显式噪声模型。比如在 $x=3$ 处，两个预测分别为 $-3$ 和 $1/3$。真实值取其中哪一个，就能改变优劣次序。若还要区分观测噪声与拟合偏差，则需要额外假设或重复观测。

### 图结构与信号

有向依赖图中的边表示先修关系。用于学习次序的子图应当无环，而相似关系和横向比较可以双向。对信号滤波，先标明时间轴、采样频率和保留的量。对一条训练曲线做平滑能辅助观察，无法把观察到的趋势变成优化机制的证明。

**一个小例子。** 对三个相邻观测 $0,9,0$，中心点的三点滑动平均为 3，中值为 0。仅凭这段序列，无法判断 9 是一次测量误差，还是确实发生过的短时变化。

**延伸阅读**　[数理逻辑](https://github.com/zuti666/MathBase/blob/5303ea341e99448d40757396f7a58dbc9547bd7d/%E7%A6%BB%E6%95%A3%E6%95%B0%E5%AD%A61%20%20%20%20%E6%95%B0%E7%90%86%E9%80%BB%E8%BE%91.md) · [组合计数](https://github.com/zuti666/MathBase/blob/5303ea341e99448d40757396f7a58dbc9547bd7d/%E7%A6%BB%E6%95%A3%E6%95%B0%E5%AD%A64%20%E7%BB%84%E5%90%88%E6%95%B0%E5%AD%A6.md) · [图论](https://github.com/zuti666/MathBase/blob/5303ea341e99448d40757396f7a58dbc9547bd7d/%E7%A6%BB%E6%95%A3%E6%95%B0%E5%AD%A65%20%20%20%20%20%E5%9B%BE%E8%AE%BA.md) · [初等数论](https://github.com/zuti666/MathBase/blob/5303ea341e99448d40757396f7a58dbc9547bd7d/%E7%A6%BB%E6%95%A3%E6%95%B0%E5%AD%A66%20%E5%88%9D%E7%AD%89%E6%95%B0%E8%AE%BA.md) · [二次型与合同变换](https://github.com/zuti666/MathBase/blob/5303ea341e99448d40757396f7a58dbc9547bd7d/%E9%AB%98%E7%AD%89%E4%BB%A3%E6%95%B0%205%20%20%E4%BA%8C%E6%AC%A1%E5%9E%8B.md) · [模矩阵与可逆性](https://github.com/zuti666/Cryptography/blob/964a20413a6fe7495b07565322ec37b690e883cd/2%E5%A4%9A%E8%A1%A8%E4%BB%A3%E6%8D%A2%E5%AF%86%E7%A0%81/MoNiJuZhen.m) · [三次样条插值](https://github.com/zuti666/numerical-analysis-method/blob/361aa0638ef8ea0197d10f49b3bba41412010f5f/3%E6%95%B0%E6%8D%AE%E6%8F%92%E5%80%BC/%E4%B8%89%E6%AC%A1%E6%A0%B7%E6%9D%A1%E6%8F%92%E5%80%BC/SanCiYangTiao.m) · [加权多项式拟合](https://github.com/zuti666/numerical-analysis-method/blob/361aa0638ef8ea0197d10f49b3bba41412010f5f/4%E6%9B%B2%E7%BA%BF%E6%8B%9F%E5%90%88/%E5%8A%A0%E6%9D%83%E6%9C%80%E5%B0%8F%E6%96%B9%E5%B7%AE%E6%8B%9F%E5%90%88/wlsfit.m) · [常微分方程与 RK4](https://github.com/zuti666/numerical-analysis-method/blob/361aa0638ef8ea0197d10f49b3bba41412010f5f/10%E5%B8%B8%E5%BE%AE%E5%88%86%E6%96%B9%E7%A8%8B%E6%95%B0%E5%80%BC%E8%A7%A3/RK4/RK4.m) · [信号与滤波](https://github.com/zuti666/Data-Science-Notes/blob/302b3041f256192347795fc615a21b100c912bf8/4.scipy/6.scipy-signal.ipynb)

## 双层主题索引

直接依赖列出理解当前主题所需的前置概念。独立数学支线也保留在索引中。

|编号|主题|直接依赖|相关章节|
|---|---|---|---|
|C01|获取、保持与评估协议|M02、M12、M14|11、12|
|C02|分类头、表征与类别竞争|M04、M11、M12|01、05、11|
|C03|连续低秩适配|M03、M04、M08、M09|05、09|
|C04|扰动、平坦性与梯度响应|M06、M08、M09、M10、M15、M17|03、08、09|
|C05|EWC 与 FS-EWC|M02、M05、M06、M07、M09、M12、M19|04、06、07、10|
|C06|检索漂移与旧索引兼容|M03、M04、M11、M12、M24|11|
|C07|序列无数据蒸馏|M01、M02、M05、M12|02、12|
|C08|智能体记忆与参数巩固|M05、M10、M11、M12|12|
|M01|集合、测度、概率空间|起点|01、06|
|M02|随机向量与二阶矩|M01、M03|01、06、07、10|
|M03|内积、投影、范数与谱|起点|01、03、08、09|
|M04|复合映射与链式法则|M03、M13|01、02、04、05、09|
|M05|似然、交叉熵与 KL|M01、M04|02、04、06、07、12|
|M06|Taylor 展开与梯度变化|M03、M04|03、04、05、08、09、10|
|M07|Fisher、GGN 与 Hessian|M02、M05、M06|02、04、06、07、10|
|M08|低秩映射与因子几何|M03、M04、M06|04、05、09|
|M09|最陡方向与 HVP|M03、M06|03、07、08|
|M10|风险、噪声与 PAC-Bayes|M02、M05、M06|09、10、12|
|M11|相似度、排序与间隔|M03、M04|11|
|M12|序列统计与决策成本|M02、M11|11、12|
|M13|函数、极限与积分|起点|01、13|
|M14|抽样、估计与检验|M02|01、06、11、12、13|
|M15|分解、条件数与谱估计|M03|03、04、08|
|M16|求根、割线与拟牛顿法|M06、M15|08、13|
|M17|线搜索与约束优化|M09|03、08|
|M18|插值、样条与拟合|M03、M13|13|
|M19|求积与微分方程|M13|10、13|
|M20|逻辑、组合与图论|起点|13|
|M21|代数结构与初等数论|M20|13|
|M22|密码学课程中的离散数学|M03、M21|13|
|M23|信号与滤波|M13|13|
|M24|特征表示与近邻检索|M03、M11|11|

## 原始资料与署名

按来源路径计数，版本、课程提纲、代码和参考资料单列，不等同于原创文章数。Data-Science-Notes 的资料按 [fengdu78, Data-Science-Notes, 2019](https://github.com/fengdu78/Data-Science-Notes) 著录，含课程译稿及配套练习。相关材料归原作者所有。

[FS-EWC 预印本](https://arxiv.org/abs/2610.37145) · [QDC 论文](https://proceedings.mlr.press/v330/goswami26a.html)

### Optimization_Algorithm · 9

- O00 [最优化课程总览](https://github.com/zuti666/Optimization_Algorithm/blob/eff382cf092ebe7e669d6f8a0fcbe5e1b4816df3/README.md)　一维搜索、无约束优化、二次与线性规划、对偶和罚函数。部分章节仅有图片或标题。
- O01 [黄金分割搜索](https://github.com/zuti666/Optimization_Algorithm/blob/eff382cf092ebe7e669d6f8a0fcbe5e1b4816df3/1%E4%B8%80%E7%BB%B4%E6%90%9C%E7%B4%A2/2%E9%BB%84%E9%87%91%E5%88%86%E5%89%B2%E6%B3%95/golddiv.m)　在单峰区间内压缩搜索区间，区间长度可作为停止判据。
- O02 [Wolfe 线搜索](https://github.com/zuti666/Optimization_Algorithm/blob/eff382cf092ebe7e669d6f8a0fcbe5e1b4816df3/1%E4%B8%80%E7%BB%B4%E6%90%9C%E7%B4%A2/6Wolfe%E4%B8%8D%E7%B2%BE%E7%A1%AE%E4%B8%80%E7%BB%B4%E6%90%9C%E7%B4%A2/wolfe.m)　沿给定方向检验充分下降及斜率条件。用于区分方向选择与步长选择。
- O03 [正定二次型的最速下降](https://github.com/zuti666/Optimization_Algorithm/blob/eff382cf092ebe7e669d6f8a0fcbe5e1b4816df3/2%E6%97%A0%E7%BA%A6%E6%9D%9F%E6%9C%80%E4%BC%98%E5%8C%96%E6%96%B9%E6%B3%95/1%E6%9C%80%E9%80%9F%E4%B8%8B%E9%99%8D%E6%B3%95/GDMin.m)　从二次型沿负梯度精确搜索，考察曲率与步长的联系。
- O04 [优化中的 Newton 法](https://github.com/zuti666/Optimization_Algorithm/blob/eff382cf092ebe7e669d6f8a0fcbe5e1b4816df3/2%E6%97%A0%E7%BA%A6%E6%9D%9F%E6%9C%80%E4%BC%98%E5%8C%96%E6%96%B9%E6%B3%95/2%E7%89%9B%E9%A1%BF%E6%B3%95/Newton.m)　对标量目标连续求两次 Jacobian，联系局部二阶模型和 Hessian。
- O05 [共轭梯度与一维搜索](https://github.com/zuti666/Optimization_Algorithm/blob/eff382cf092ebe7e669d6f8a0fcbe5e1b4816df3/2%E6%97%A0%E7%BA%A6%E6%9D%9F%E6%9C%80%E4%BC%98%E5%8C%96%E6%96%B9%E6%B3%95/3%E5%85%B1%E8%BD%AD%E6%96%B9%E5%90%91%E6%B3%95/FR.m)　FR 方向递推结合黄金分割搜索。区分共轭性与一般欧氏正交性。
- O06 [BFGS 拟 Newton 更新](https://github.com/zuti666/Optimization_Algorithm/blob/eff382cf092ebe7e669d6f8a0fcbe5e1b4816df3/2%E6%97%A0%E7%BA%A6%E6%9D%9F%E6%9C%80%E4%BC%98%E5%8C%96%E6%96%B9%E6%B3%95/4%E6%8B%9F%E7%89%9B%E9%A1%BF%E6%B3%95/BFGS.m)　用相邻迭代点的位移和梯度差构造逆 Hessian 近似。
- O07 [DFP 拟 Newton 更新](https://github.com/zuti666/Optimization_Algorithm/blob/eff382cf092ebe7e669d6f8a0fcbe5e1b4816df3/2%E6%97%A0%E7%BA%A6%E6%9D%9F%E6%9C%80%E4%BC%98%E5%8C%96%E6%96%B9%E6%B3%95/4%E6%8B%9F%E7%89%9B%E9%A1%BF%E6%B3%95/DFP.m)　可与 BFGS 对照，核对割线条件及曲率分母的假设。
- O08 [凸二次规划与有效集](https://github.com/zuti666/Optimization_Algorithm/blob/eff382cf092ebe7e669d6f8a0fcbe5e1b4816df3/3%E7%BA%A6%E6%9D%9F%E6%9C%80%E4%BC%98%E5%8C%96%E6%96%B9%E6%B3%95/%E6%9C%89%E6%95%88%E9%9B%86%E6%B3%95%E8%A7%A3%E4%BA%8C%E6%AC%A1%E8%A7%84%E5%88%92/qpact.m)　用等式与不等式刻画可行域，理解二次代价与硬约束的区别。

### MathBase · 38

- A00 [课程索引](https://github.com/zuti666/MathBase/blob/5303ea341e99448d40757396f7a58dbc9547bd7d/README.md)　课程目录入口。按内容对相似稿和提纲去重。
- A01 [函数与映射](https://github.com/zuti666/MathBase/blob/5303ea341e99448d40757396f7a58dbc9547bd7d/%E5%87%BD%E6%95%B0%E7%9A%84%E6%A6%82%E5%BF%B5%E5%8F%8A%E7%89%B9%E5%BE%81.md)　定义域、函数表示、分段函数与映射性质。
- A02 [基本初等函数](https://github.com/zuti666/MathBase/blob/5303ea341e99448d40757396f7a58dbc9547bd7d/%E5%9F%BA%E6%9C%AC%E5%88%9D%E7%AD%89%E5%87%BD%E6%95%B0.md)　指数、对数、三角函数和运算规则。
- A03 [密码学课程提纲](https://github.com/zuti666/MathBase/blob/5303ea341e99448d40757396f7a58dbc9547bd7d/%E5%AF%86%E7%A0%81%E5%AD%A6.md)　只有五个主题标题。关联独立的 Cryptography 课程仓库。
- A04 [数值计算方法](https://github.com/zuti666/MathBase/blob/5303ea341e99448d40757396f7a58dbc9547bd7d/%E6%95%B0%E5%80%BC%E8%AE%A1%E7%AE%97%E6%96%B9%E6%B3%95.md)　以图片为主的 MATLAB 提纲，覆盖范数、分解、插值、求解与微分方程。
- A05 [极限与收敛](https://github.com/zuti666/MathBase/blob/5303ea341e99448d40757396f7a58dbc9547bd7d/%E6%95%B0%E5%88%97%E6%9E%81%E9%99%90%E4%B8%8E%E5%87%BD%E6%95%B0%E6%9E%81%E9%99%90.md)　数列极限、函数极限和收敛判据。
- A06 [实数与完备性](https://github.com/zuti666/MathBase/blob/5303ea341e99448d40757396f7a58dbc9547bd7d/%E6%95%B0%E5%AD%A6%E5%88%86%E6%9E%90/%E7%AC%AC%E4%B8%80%E7%AB%A0%20%E5%AE%9E%E6%95%B0%E9%9B%86%E5%8F%8A%E5%AE%9E%E6%95%B0%E5%AE%8C%E5%A4%87%E6%80%A7.md)　确界、单调有界初稿。含旧本地图片引用。
- A07 [总体、样本与统计量](https://github.com/zuti666/MathBase/blob/5303ea341e99448d40757396f7a58dbc9547bd7d/%E6%95%B0%E7%90%86%E7%BB%9F%E8%AE%A1%E4%B8%80%201.1%20%E5%9F%BA%E6%9C%AC%E6%A6%82%E5%BF%B5.md)　区分总体分布、抽样和样本观测，是阅读实验估计的起点。
- A08 [充分统计量与完备性](https://github.com/zuti666/MathBase/blob/5303ea341e99448d40757396f7a58dbc9547bd7d/%E6%95%B0%E7%90%86%E7%BB%9F%E8%AE%A1%E4%B8%80%201.2%20%E5%85%85%E5%88%86%E7%BB%9F%E8%AE%A1%E9%87%8F%E4%B8%8E%E5%AE%8C%E5%A4%87%E7%BB%9F%E8%AE%A1%E9%87%8F.md)　充分性与因子分解定理。统计完备性与实数完备性是不同概念。
- A09 [抽样分布](https://github.com/zuti666/MathBase/blob/5303ea341e99448d40757396f7a58dbc9547bd7d/%E6%95%B0%E7%90%86%E7%BB%9F%E8%AE%A1%E4%B8%80%201.3%20%E6%8A%BD%E6%A0%B7%E5%88%86%E5%B8%83.md)　从正态分布及样本统计量的分布，理解估计的不确定性。
- A10 [回归与最小二乘](https://github.com/zuti666/MathBase/blob/5303ea341e99448d40757396f7a58dbc9547bd7d/%E6%95%B0%E7%90%86%E7%BB%9F%E8%AE%A1%E4%B8%89%E5%9B%9E%E5%BD%92%E5%88%86%E6%9E%90.md)　一元线性回归、参数估计、最小二乘和最大似然。
- A11 [参数估计与假设检验](https://github.com/zuti666/MathBase/blob/5303ea341e99448d40757396f7a58dbc9547bd7d/%E6%95%B0%E7%90%86%E7%BB%9F%E8%AE%A1%E4%BA%8C%E5%8F%82%E6%95%B0%E4%BC%B0%E8%AE%A1%E4%B8%8E%E5%81%87%E8%AE%BE%E6%A3%80%E9%AA%8C.md)　点估计、区间估计、似然比与方差分析。先明确重复实验的抽样单位。
- A12 [多元正态分布](https://github.com/zuti666/MathBase/blob/5303ea341e99448d40757396f7a58dbc9547bd7d/%E6%95%B0%E7%90%86%E7%BB%9F%E8%AE%A1%E4%BA%94%E5%A4%9A%E5%85%83%E6%AD%A3%E6%80%81%E5%88%86%E5%B8%83.md)　均值与协方差的估计。二阶矩的恒等式不要求服从正态分布。
- A13 [贝叶斯估计与决策](https://github.com/zuti666/MathBase/blob/5303ea341e99448d40757396f7a58dbc9547bd7d/%E6%95%B0%E7%90%86%E7%BB%9F%E8%AE%A1%E5%9B%9B%E8%B4%9D%E5%8F%B6%E6%96%AF%E4%BC%B0%E8%AE%A1.md)　后验分布、损失和贝叶斯风险。PAC-Bayes 另需泛化界条件。
- A14 [无穷小与无穷大](https://github.com/zuti666/MathBase/blob/5303ea341e99448d40757396f7a58dbc9547bd7d/%E6%97%A0%E7%A9%B7%E5%B0%8F%E4%B8%8E%E6%97%A0%E7%A9%B7%E5%A4%A7.md)　极限知识的图片补充，与综合笔记归在同一主题。
- A15 [从频率到概率](https://github.com/zuti666/MathBase/blob/5303ea341e99448d40757396f7a58dbc9547bd7d/%E6%A6%82%E7%8E%87%E8%AE%BA2%20%20%20%20%20%20%20%E9%A2%91%E7%8E%87%E4%B8%8E%E6%A6%82%E7%8E%87.md)　事件、频率、概率及切比雪夫不等式。
- A16 [随机变量与分布](https://github.com/zuti666/MathBase/blob/5303ea341e99448d40757396f7a58dbc9547bd7d/%E6%A6%82%E7%8E%87%E8%AE%BA3%20%20%20%20%20%20%E9%9A%8F%E6%9C%BA%E5%8F%98%E9%87%8F%E5%8F%8A%E5%85%B6%E5%88%86%E5%B8%83.md)　离散与连续分布、随机变量的概率描述。
- A17 [期望、方差与协方差](https://github.com/zuti666/MathBase/blob/5303ea341e99448d40757396f7a58dbc9547bd7d/%E6%A6%82%E7%8E%87%E8%AE%BA4%20%20%20%20%20%20%E9%9A%8F%E6%9C%BA%E5%8F%98%E9%87%8F%E7%9A%84%E6%95%B0%E5%AD%97%E7%89%B9%E5%BE%81.md)　随机向量的二阶矩是区分逐样本 Fisher 与批均值梯度外积的基础。
- A18 [求极限](https://github.com/zuti666/MathBase/blob/5303ea341e99448d40757396f7a58dbc9547bd7d/%E6%B1%82%E6%9E%81%E9%99%90.md)　只有标题，按占位稿归档。
- A19 [广义线性模型](https://github.com/zuti666/MathBase/blob/5303ea341e99448d40757396f7a58dbc9547bd7d/%E7%9F%A5%E8%AF%86%E6%89%A9%E5%B1%953%20%E5%B9%BF%E4%B9%89%E7%BA%BF%E6%80%A7%E6%A8%A1%E5%9E%8B.md)　指数分布族与常用响应分布。与主页 GLM 稿高度重合，作为早期稿关联。
- A20 [数理逻辑](https://github.com/zuti666/MathBase/blob/5303ea341e99448d40757396f7a58dbc9547bd7d/%E7%A6%BB%E6%95%A3%E6%95%B0%E5%AD%A61%20%20%20%20%E6%95%B0%E7%90%86%E9%80%BB%E8%BE%91.md)　命题公式、赋值和真值表。用于区分假设、充分条件和反例。
- A21 [集合与关系](https://github.com/zuti666/MathBase/blob/5303ea341e99448d40757396f7a58dbc9547bd7d/%E7%A6%BB%E6%95%A3%E6%95%B0%E5%AD%A62%20%20%20%E9%9B%86%E5%90%88%E8%AE%BA.md)　集合代数、二元关系和映射，补充主页的集合基础。
- A22 [代数结构](https://github.com/zuti666/MathBase/blob/5303ea341e99448d40757396f7a58dbc9547bd7d/%E7%A6%BB%E6%95%A3%E6%95%B0%E5%AD%A63%20%20%E4%BB%A3%E6%95%B0%E7%BB%93%E6%9E%84.md)　同态、群、环与域。连到模运算和密码学课程，保留独立数学分支。
- A23 [组合计数](https://github.com/zuti666/MathBase/blob/5303ea341e99448d40757396f7a58dbc9547bd7d/%E7%A6%BB%E6%95%A3%E6%95%B0%E5%AD%A64%20%E7%BB%84%E5%90%88%E6%95%B0%E5%AD%A6.md)　排列组合、多重集与二项式定理。
- A24 [图论](https://github.com/zuti666/MathBase/blob/5303ea341e99448d40757396f7a58dbc9547bd7d/%E7%A6%BB%E6%95%A3%E6%95%B0%E5%AD%A65%20%20%20%20%20%E5%9B%BE%E8%AE%BA.md)　顶点、边、路径与连通性。可用来描述知识网络结构。
- A25 [初等数论](https://github.com/zuti666/MathBase/blob/5303ea341e99448d40757396f7a58dbc9547bd7d/%E7%A6%BB%E6%95%A3%E6%95%B0%E5%AD%A66%20%E5%88%9D%E7%AD%89%E6%95%B0%E8%AE%BA.md)　整除、最大公因数、同余与欧拉定理。连接模逆与模幂练习。
- A26 [连续性](https://github.com/zuti666/MathBase/blob/5303ea341e99448d40757396f7a58dbc9547bd7d/%E8%BF%9E%E7%BB%AD.md)　间断点、连续性与区间性质。
- A27 [二次型与合同变换](https://github.com/zuti666/MathBase/blob/5303ea341e99448d40757396f7a58dbc9547bd7d/%E9%AB%98%E7%AD%89%E4%BB%A3%E6%95%B0%205%20%20%E4%BA%8C%E6%AC%A1%E5%9E%8B.md)　标准形、正定性和坐标变换。用于读方向曲率与 EWC 二次惩罚。
- A28 [向量组与线性相关](https://github.com/zuti666/MathBase/blob/5303ea341e99448d40757396f7a58dbc9547bd7d/%E9%AB%98%E7%AD%89%E4%BB%A3%E6%95%B01%20%E5%90%91%E9%87%8F%E7%BB%84.md)　线性组合、张成与秩，支撑低秩适配。
- A29 [矩阵运算与分解](https://github.com/zuti666/MathBase/blob/5303ea341e99448d40757396f7a58dbc9547bd7d/%E9%AB%98%E7%AD%89%E4%BB%A3%E6%95%B01%20%E7%9F%A9%E9%98%B5.md)　综合复习稿，包含基变换、对角化和最小二乘，与专题稿合并阅读。
- A30 [行列式](https://github.com/zuti666/MathBase/blob/5303ea341e99448d40757396f7a58dbc9547bd7d/%E9%AB%98%E7%AD%89%E4%BB%A3%E6%95%B02%20%20%E8%A1%8C%E5%88%97%E5%BC%8F.md)　排列、行列式性质和计算。连接矩阵可逆条件。
- A31 [线性方程组](https://github.com/zuti666/MathBase/blob/5303ea341e99448d40757396f7a58dbc9547bd7d/%E9%AB%98%E7%AD%89%E4%BB%A3%E6%95%B04%20%E7%BA%BF%E6%80%A7%E6%96%B9%E7%A8%8B%E7%BB%84.md)　消元、齐次系统与解空间。
- A32 [线性空间](https://github.com/zuti666/MathBase/blob/5303ea341e99448d40757396f7a58dbc9547bd7d/%E9%AB%98%E7%AD%89%E4%BB%A3%E6%95%B06%20%20%E7%BA%BF%E6%80%A7%E7%A9%BA%E9%97%B4.md)　集合、映射、子空间与基。
- A33 [线性变换与谱](https://github.com/zuti666/MathBase/blob/5303ea341e99448d40757396f7a58dbc9547bd7d/%E9%AB%98%E7%AD%89%E4%BB%A3%E6%95%B07%20%20%E7%BA%BF%E6%80%A7%E5%8F%98%E6%8D%A2.md)　特征值、特征向量、核与像。与 Hessian 的谱分析相连。
- A34 [欧氏空间与正交投影](https://github.com/zuti666/MathBase/blob/5303ea341e99448d40757396f7a58dbc9547bd7d/%E9%AB%98%E7%AD%89%E4%BB%A3%E6%95%B09%20%20%20%20%20%20%20%20%20%20%E6%AC%A7%E5%87%A0%E9%87%8C%E5%BE%97%E7%A9%BA%E9%97%B4.md)　内积、正交基、实对称矩阵对角化与子空间距离。连接检索相似度和最小二乘。
- A35 [函数、极限与连续](https://github.com/zuti666/MathBase/blob/5303ea341e99448d40757396f7a58dbc9547bd7d/%E9%AB%98%E7%AD%89%E6%95%B0%E5%AD%A61%20%E5%87%BD%E6%95%B0%20%E6%9E%81%E9%99%90%20%E8%BF%9E%E7%BB%AD.md)　复合函数、逆函数、极限和连续性。作为微分与积分的前置单元。
- A36 [一元微分与 Taylor 公式](https://github.com/zuti666/MathBase/blob/5303ea341e99448d40757396f7a58dbc9547bd7d/%E9%AB%98%E7%AD%89%E6%95%B0%E5%AD%A62%20%E4%B8%80%E5%85%83%E5%87%BD%E6%95%B0%E5%BE%AE%E5%88%86%E5%AD%A6.md)　把参数变化限制到一条直线上，可用一元微分研究方向曲率。
- A37 [一元积分](https://github.com/zuti666/MathBase/blob/5303ea341e99448d40757396f7a58dbc9547bd7d/%E9%AB%98%E7%AD%89%E6%95%B0%E5%AD%A63%20%E4%B8%80%E5%85%83%E5%87%BD%E6%95%B0%E7%A7%AF%E5%88%86%E5%AD%A6.md)　定积分和变上限积分。连接有限位移下的梯度路径积分。

### Cryptography · 6

- A38 [密码学实验目录](https://github.com/zuti666/Cryptography/blob/964a20413a6fe7495b07565322ec37b690e883cd/README.md)　本科课程的实验索引。归入离散数学，暂不涉及持续学习。
- A39 [模逆元](https://github.com/zuti666/Cryptography/blob/964a20413a6fe7495b07565322ec37b690e883cd/1%E5%8D%95%E8%A1%A8%E4%BB%A3%E6%8D%A2/%E6%B1%82%E9%80%86%E5%85%83/NiYuan.m)　模逆元课程练习。与多表代换目录下的同名程序内容相同。
- A40 [模矩阵与可逆性](https://github.com/zuti666/Cryptography/blob/964a20413a6fe7495b07565322ec37b690e883cd/2%E5%A4%9A%E8%A1%A8%E4%BB%A3%E6%8D%A2%E5%AF%86%E7%A0%81/MoNiJuZhen.m)　模 26 的矩阵逆练习。可对照实数域可逆与模环上可逆的区别。
- A41 [置换与布尔运算](https://github.com/zuti666/Cryptography/blob/964a20413a6fe7495b07565322ec37b690e883cd/3DES/DESJiaMi.m)　第三组课程练习为 DES，连接离散数学中的置换和布尔代数。
- A42 [快速模幂](https://github.com/zuti666/Cryptography/blob/964a20413a6fe7495b07565322ec37b690e883cd/4RSA/%E5%BF%AB%E9%80%9F%E6%8C%87%E6%95%B0%E7%AE%97%E6%B3%95/KuaiSuZhiShu.m)　模幂的 MATLAB 课程练习，配合同余和初等数论阅读。
- A43 [有限域与椭圆曲线](https://github.com/zuti666/Cryptography/blob/964a20413a6fe7495b07565322ec37b690e883cd/5ELGamal%E5%AF%86%E7%A0%81%E4%BD%93%E5%88%B6/Jia.m)　课程目录含椭圆曲线点加法练习，先回到有限域和群运算。

### numerical-analysis-method · 16

- O09 [矩阵范数与向量范数](https://github.com/zuti666/numerical-analysis-method/blob/361aa0638ef8ea0197d10f49b3bba41412010f5f/1%E7%9F%A9%E9%98%B5%E7%89%B9%E5%BE%81%E9%87%8F/3%E7%9F%A9%E9%98%B5%E7%9A%84%E8%8C%83%E6%95%B0/FanShu.m)　比较 1 范数、2 范数、无穷范数和 Frobenius 范数。
- O10 [谱条件数](https://github.com/zuti666/numerical-analysis-method/blob/361aa0638ef8ea0197d10f49b3bba41412010f5f/1%E7%9F%A9%E9%98%B5%E7%89%B9%E5%BE%81%E9%87%8F/4%E7%9F%A9%E9%98%B5%E7%9A%84%E6%9D%A1%E4%BB%B6%E6%95%B0/PuTiaoJianShu.m)　计算示例矩阵的条件数，联系输入误差与线性求解敏感度。
- O11 [幂法与谱半径](https://github.com/zuti666/numerical-analysis-method/blob/361aa0638ef8ea0197d10f49b3bba41412010f5f/1%E7%9F%A9%E9%98%B5%E7%89%B9%E5%BE%81%E9%87%8F/5%E7%9F%A9%E9%98%B5%E7%89%B9%E5%BE%81%E5%80%BC%E5%92%8C%E7%89%B9%E5%BE%81%E5%90%91%E9%87%8F/%E4%B9%98%E5%B9%82%E6%B3%95/ChengMi.m)　原例中最大代数特征值约 2.459901，谱范数约 3.463703。主模特征值为负，可用来检查曲率界。
- O12 [标准正交基](https://github.com/zuti666/numerical-analysis-method/blob/361aa0638ef8ea0197d10f49b3bba41412010f5f/1%E7%9F%A9%E9%98%B5%E7%89%B9%E5%BE%81%E9%87%8F/6%E6%A0%87%E5%87%86%E6%AD%A3%E4%BA%A4%E5%9F%BA/Borth.m)　通过正交基的 Gram 矩阵检验列正交性，联系子空间投影。
- O13 [LU 分解](https://github.com/zuti666/numerical-analysis-method/blob/361aa0638ef8ea0197d10f49b3bba41412010f5f/2%E7%9F%A9%E9%98%B5%E5%88%86%E8%A7%A3/AdvanceLUDecomposition.m)　考察分解与三角求解，作为直接法基础。
- O14 [奇异值分解与线性求解](https://github.com/zuti666/numerical-analysis-method/blob/361aa0638ef8ea0197d10f49b3bba41412010f5f/5%E7%BA%BF%E6%80%A7%E6%96%B9%E7%A8%8B%E7%BB%84%E6%B1%82%E8%A7%A3/%E5%A5%87%E5%BC%82%E5%80%BC%E5%88%86%E8%A7%A3%E6%B3%95/li6_11.m)　从方阵 SVD 解方程的作业延伸到秩、奇异值与截断。
- O15 [SOR 松弛迭代](https://github.com/zuti666/numerical-analysis-method/blob/361aa0638ef8ea0197d10f49b3bba41412010f5f/5%E7%BA%BF%E6%80%A7%E6%96%B9%E7%A8%8B%E7%BB%84%E6%B1%82%E8%A7%A3/SOR%E6%9D%BE%E5%BC%9B%E8%BF%AD%E4%BB%A3/sor.m)　调整松弛参数并观察线性迭代的收敛性。
- O16 [Lagrange 插值](https://github.com/zuti666/numerical-analysis-method/blob/361aa0638ef8ea0197d10f49b3bba41412010f5f/3%E6%95%B0%E6%8D%AE%E6%8F%92%E5%80%BC/%E5%A4%9A%E9%A1%B9%E5%BC%8F%E6%8F%92%E5%80%BC%EF%BC%88%E6%8B%89%E6%A0%BC%E6%9C%97%E6%97%A5%E6%8F%92%E5%80%BC%E6%8F%92%E5%80%BC%EF%BC%89/lagrange1.m)　从离散节点构造插值基，区别于带残差的拟合。
- O17 [三次样条插值](https://github.com/zuti666/numerical-analysis-method/blob/361aa0638ef8ea0197d10f49b3bba41412010f5f/3%E6%95%B0%E6%8D%AE%E6%8F%92%E5%80%BC/%E4%B8%89%E6%AC%A1%E6%A0%B7%E6%9D%A1%E6%8F%92%E5%80%BC/SanCiYangTiao.m)　分段多项式与光滑拼接的课程例题。
- O18 [加权多项式拟合](https://github.com/zuti666/numerical-analysis-method/blob/361aa0638ef8ea0197d10f49b3bba41412010f5f/4%E6%9B%B2%E7%BA%BF%E6%8B%9F%E5%90%88/%E5%8A%A0%E6%9D%83%E6%9C%80%E5%B0%8F%E6%96%B9%E5%B7%AE%E6%8B%9F%E5%90%88/wlsfit.m)　从最小二乘推广到不同样本权重，比较拟合误差的定义。
- O19 [不动点迭代](https://github.com/zuti666/numerical-analysis-method/blob/361aa0638ef8ea0197d10f49b3bba41412010f5f/6%E9%9D%9E%E7%BA%BF%E6%80%A7%E6%96%B9%E7%A8%8B%E7%9A%84%E6%95%B0%E5%80%BC%E6%96%B9%E6%B3%95/%E4%B8%8D%E5%8A%A8%E7%82%B9%E8%BF%AD%E4%BB%A3/fipt.m)　比较迭代差、方程残差与真实误差，明确停止准则。
- O20 [求根中的 Newton 法](https://github.com/zuti666/numerical-analysis-method/blob/361aa0638ef8ea0197d10f49b3bba41412010f5f/6%E9%9D%9E%E7%BA%BF%E6%80%A7%E6%96%B9%E7%A8%8B%E7%9A%84%E6%95%B0%E5%80%BC%E6%96%B9%E6%B3%95/%E7%89%9B%E9%A1%BF%E8%BF%AD%E4%BB%A3%E6%B3%95/Newton.m)　用函数值和导数求标量方程的根，与最优化中求梯度零点相区分。
- O21 [Broyden 与非线性系统](https://github.com/zuti666/numerical-analysis-method/blob/361aa0638ef8ea0197d10f49b3bba41412010f5f/7%E9%9D%9E%E7%BA%BF%E6%80%A7%E6%96%B9%E7%A8%8B%E7%BB%84/Broyden%E6%B3%95/Broyden2.m)　用残差变化和位移作秩一修正，联系拟 Newton 法的割线关系。
- O22 [复合 Simpson 求积](https://github.com/zuti666/numerical-analysis-method/blob/361aa0638ef8ea0197d10f49b3bba41412010f5f/7%E9%9D%9E%E7%BA%BF%E6%80%A7%E6%96%B9%E7%A8%8B%E7%BB%84/8%E6%95%B0%E5%80%BC%E7%A7%AF%E5%88%86/%E5%A4%8D%E5%90%88%E8%BE%9B%E6%99%AE%E6%A3%AE%E6%B1%82%E7%A7%AF/Simpson.m)　由沿途采样值估算积分。可延伸到损失路径积分的数值校验。
- O23 [Romberg 求积](https://github.com/zuti666/numerical-analysis-method/blob/361aa0638ef8ea0197d10f49b3bba41412010f5f/7%E9%9D%9E%E7%BA%BF%E6%80%A7%E6%96%B9%E7%A8%8B%E7%BB%84/8%E6%95%B0%E5%80%BC%E7%A7%AF%E5%88%86/%E9%BE%99%E8%B4%9D%E6%A0%BC%E6%B1%82%E7%A7%AF/romberg.m)　通过网格加密和外推检验积分近似，区分数值结果与解析上界。
- O24 [常微分方程与 RK4](https://github.com/zuti666/numerical-analysis-method/blob/361aa0638ef8ea0197d10f49b3bba41412010f5f/10%E5%B8%B8%E5%BE%AE%E5%88%86%E6%96%B9%E7%A8%8B%E6%95%B0%E5%80%BC%E8%A7%A3/RK4/RK4.m)　从同一时间步内四次斜率估计理解数值积分及误差阶。

### Data-Science-Notes · 14

- D00 [线性代数与矩阵微积分](https://github.com/zuti666/Data-Science-Notes/blob/302b3041f256192347795fc615a21b100c912bf8/0.math/1.CS229/markdown/1.CS229-LinearAlgebra.md)　CS229 译稿。第 3 节含迹、范数、秩、二次型和谱，第 4 节含梯度、Hessian 和最小二乘。
- D01 [概率论与协方差](https://github.com/zuti666/Data-Science-Notes/blob/302b3041f256192347795fc615a21b100c912bf8/0.math/1.CS229/markdown/2.CS229-Prob.md)　CS229 译稿。从条件概率、期望和方差进入协方差、随机向量与多元高斯。
- D02 [数值线性代数](https://github.com/zuti666/Data-Science-Notes/blob/302b3041f256192347795fc615a21b100c912bf8/4.scipy/3.scipy-linalg.ipynb)　SciPy 练习。以线性方程组求解连接矩阵运算与数值算法。
- D03 [稀疏矩阵](https://github.com/zuti666/Data-Science-Notes/blob/302b3041f256192347795fc615a21b100c912bf8/4.scipy/8.scipy-sparse.ipynb)　SciPy 练习。稀疏矩阵的存储形式可作为数值线性代数的独立分支。
- D04 [非线性方程与最小二乘](https://github.com/zuti666/Data-Science-Notes/blob/302b3041f256192347795fc615a21b100c912bf8/4.scipy/2.scipy-optimize.ipynb)　SciPy 练习。区分方程求根和最小化残差，用于核对优化笔记。
- D05 [概率分布与统计计算](https://github.com/zuti666/Data-Science-Notes/blob/302b3041f256192347795fc615a21b100c912bf8/4.scipy/4.scipy-stats.ipynb)　SciPy 练习。比较连续分布的数值计算与概率定义。
- D06 [概率分布可视化](https://github.com/zuti666/Data-Science-Notes/blob/302b3041f256192347795fc615a21b100c912bf8/5.data-visualization/1.matplotlib/plot_distribution/plot_distribution.ipynb)　Matplotlib 示例。区分二项分布的概率质量与连续分布的密度。
- D07 [数值积分](https://github.com/zuti666/Data-Science-Notes/blob/302b3041f256192347795fc615a21b100c912bf8/4.scipy/5.scipy-integrate.ipynb)　SciPy 练习。从体积计算进入积分近似，可迁移至路径积分的数值验证。
- D08 [插值与函数近似](https://github.com/zuti666/Data-Science-Notes/blob/302b3041f256192347795fc615a21b100c912bf8/4.scipy/7.scipy-interpolate.ipynb)　SciPy 练习。连接一维插值与数值分析。
- D09 [信号与滤波](https://github.com/zuti666/Data-Science-Notes/blob/302b3041f256192347795fc615a21b100c912bf8/4.scipy/6.scipy-signal.ipynb)　SciPy 练习。中值滤波与滤波器设计，保留为数学应用旁支。
- D10 [距离与近邻检索](https://github.com/zuti666/Data-Science-Notes/blob/302b3041f256192347795fc615a21b100c912bf8/4.scipy/10.scipy-spatial.ipynb)　SciPy 练习。在固定表示下寻找近邻，为理解检索排名提供计算实例。
- D11 [自动微分与计算图](https://github.com/zuti666/Data-Science-Notes/blob/302b3041f256192347795fc615a21b100c912bf8/8.deep-learning/PyTorch_beginner/60%E5%88%86%E9%92%9F%E5%85%A5%E9%97%A8PyTorch-2.AUTOGRAD.ipynb)　PyTorch 旧版中文教程。用于理解张量、梯度与反向求导，代码需复核版本。
- D12 [特征缩放与 TF-IDF](https://github.com/zuti666/Data-Science-Notes/blob/302b3041f256192347795fc615a21b100c912bf8/9.feature-engineering/4.%E7%89%B9%E5%BE%81%E7%BC%A9%E6%94%BE%E7%9A%84%E6%95%88%E6%9E%9C%EF%BC%9A%E4%BB%8E%E8%AF%8D%E8%A2%8B%E5%88%B0_TF-IDF.ipynb)　《面向机器学习的特征工程》译本配套示例。为文本检索提供稀疏表示参照。
- D13 [PCA 与奇异值分解](https://github.com/zuti666/Data-Science-Notes/blob/302b3041f256192347795fc615a21b100c912bf8/9.feature-engineering/6.%E9%99%8D%E7%BB%B4%EF%BC%9A%E7%94%A8_PCA_%E5%8E%8B%E7%BC%A9%E6%95%B0%E6%8D%AE%E9%9B%86.ipynb)　《面向机器学习的特征工程》译本配套示例。与主页 PCA 笔记对应，讨论降维、SVD 和压缩。

### zuti666.github.io · 65

- N01 [Continual Learning 2 methods](https://github.com/zuti666/zuti666.github.io/blob/729cf83a7a5dc0b923dcdab7f43521691f1600af/_posts/ContinualLearning/2024-01-12-ContinualLearning%202%20Methods.md)　ContinualLearning · 2024-01-12
- N02 [Paper Reading Note 1---Learning a Similarity Metric Discriminatively with Application to Face Verification 2005](https://github.com/zuti666/zuti666.github.io/blob/729cf83a7a5dc0b923dcdab7f43521691f1600af/_posts/ContinualLearning/2024-08-12-Paper%20Reading%20Note%201%20Learning%20a%20Similarity%20Metric%20Discriminatively%20with%20Application%20to%20Face%20Verification%202005.md)　ContinualLearning · 2024-08-12
- N03 [Continual Learning 1 Introduction](https://github.com/zuti666/zuti666.github.io/blob/729cf83a7a5dc0b923dcdab7f43521691f1600af/_posts/ContinualLearning/2024-1-10-ContinualLearning%201%20Introduction.md)　ContinualLearning · 2024-1-10
- N04 [Continual Learning 3 Future directions](https://github.com/zuti666/zuti666.github.io/blob/729cf83a7a5dc0b923dcdab7f43521691f1600af/_posts/ContinualLearning/2024-1-14-Continual%20Learning%203%20Future%20directions.md)　ContinualLearning · 2024-1-14
- N05 [Paper Reading Note2---SDC-ADC-LDC](https://github.com/zuti666/zuti666.github.io/blob/729cf83a7a5dc0b923dcdab7f43521691f1600af/_posts/ContinualLearning/2024-9-20-Paper%20Reading%20Note%202%20SDC-ADC-LDC.md)　ContinualLearning · 2024-9-20
- N06 [Paper Reading 3 Continual Learning in Image Retrieval-- My summary](https://github.com/zuti666/zuti666.github.io/blob/729cf83a7a5dc0b923dcdab7f43521691f1600af/_posts/ContinualLearning/2024-9-25-Paper%20Reading%203%20%20Continual%20Learning%20in%20Image%20Retrieva%20My%20summary.md)　ContinualLearning · 2024-9-25
- N07 [Paper Reading 4 Distributed continual learning](https://github.com/zuti666/zuti666.github.io/blob/729cf83a7a5dc0b923dcdab7f43521691f1600af/_posts/ContinualLearning/2024-9-25-Paper%20Reading%204%20%20Distributed%20continual%20learning.md)　ContinualLearning · 2024-9-25
- N08 [Paper Reading Note3---Continual Learning in Image Retrieval  MMD](https://github.com/zuti666/zuti666.github.io/blob/729cf83a7a5dc0b923dcdab7f43521691f1600af/_posts/ContinualLearning/2024-9-25-Paper%20Reading%20Note%203%20%20Continual%20Learning%20in%20Image%20Retrieva%20MMD%28AI%29.md)　ContinualLearning · 2024-9-25
- N09 [Paper Reading Note3---Continual Learning in Image Retrieval C2LR](https://github.com/zuti666/zuti666.github.io/blob/729cf83a7a5dc0b923dcdab7f43521691f1600af/_posts/ContinualLearning/2024-9-26-Paper%20Reading%20Note%203%20%20Continual%20Learning%20in%20Image%20Retrieva%20C2LR%28AI%29.md)　ContinualLearning · 2024-9-26
- N10 [Paper Reading Note3---Continual Learning in Image Retrieval BCT](https://github.com/zuti666/zuti666.github.io/blob/729cf83a7a5dc0b923dcdab7f43521691f1600af/_posts/ContinualLearning/2024-9-27-Paper%20Reading%20Note%203%20%20Continual%20Learning%20in%20Image%20Retrieva%20BCT%28AI%29%20.md)　ContinualLearning · 2024-9-27
- N11 [Rethink Optimizer · LoRA 与随机扰动](https://github.com/zuti666/zuti666.github.io/blob/729cf83a7a5dc0b923dcdab7f43521691f1600af/_posts/ContinualLearning/2025-3-10-ContinualLearning%206%20Rethink%20Optimer.md)　ContinualLearning · 2025-3-10
- N12 [Continual Learning  Try to analyze and understand Noise 1](https://github.com/zuti666/zuti666.github.io/blob/729cf83a7a5dc0b923dcdab7f43521691f1600af/_posts/ContinualLearning/2025-5-13-ContinualLearning%206%20Try%20to%20Analyse%20Noise.md)　ContinualLearning · 2025-5-13
- N13 [Try to Analyse Noise 2 · 后验分布](https://github.com/zuti666/zuti666.github.io/blob/729cf83a7a5dc0b923dcdab7f43521691f1600af/_posts/ContinualLearning/2025-5-14-ContinualLearning%206%20Try%20to%20Analyse%20Noise2.md)　ContinualLearning · 2025-5-14
- N14 [From Begin Math · PAC-Bayes](https://github.com/zuti666/zuti666.github.io/blob/729cf83a7a5dc0b923dcdab7f43521691f1600af/_posts/ContinualLearning/2025-5-15-ContinualLearning%208%20From%20Begin%20Math.md)　ContinualLearning · 2025-5-15
- N15 [Continual Learning  7 SAM-LoRA](https://github.com/zuti666/zuti666.github.io/blob/729cf83a7a5dc0b923dcdab7f43521691f1600af/_posts/ContinualLearning/2025-5-3-ContinualLearning%206%20Rethink%20SAM-LoRA.md)　ContinualLearning · 2025-5-3
- N16 [Experiment Record](https://github.com/zuti666/zuti666.github.io/blob/729cf83a7a5dc0b923dcdab7f43521691f1600af/_posts/ContinualLearning/Experiment%20Record.md)　ContinualLearning · 无日期材料
- N17 [Logic Idea](https://github.com/zuti666/zuti666.github.io/blob/729cf83a7a5dc0b923dcdab7f43521691f1600af/_posts/ContinualLearning/Logic%20Idea.md)　ContinualLearning · 无日期材料
- N18 [公式原文 · Flat minima 与泛化](https://github.com/zuti666/zuti666.github.io/blob/729cf83a7a5dc0b923dcdab7f43521691f1600af/_posts/ContinualLearning/%E5%85%AC%E5%BC%8F%E5%8E%9F%E6%96%87.md)　ContinualLearning · 无日期材料
- N19 [1. Origin Papers](https://github.com/zuti666/zuti666.github.io/blob/729cf83a7a5dc0b923dcdab7f43521691f1600af/_posts/LLM/1.%20Origin%20Papers.md)　LLM · 无日期材料
- N20 [Note   LLM learning](https://github.com/zuti666/zuti666.github.io/blob/729cf83a7a5dc0b923dcdab7f43521691f1600af/_posts/LLM/2024-11-25-Note%20%20LLM.%20learning.md)　LLM · 2024-11-25
- N21 [Paper Reading 5 Continual learning LLM1](https://github.com/zuti666/zuti666.github.io/blob/729cf83a7a5dc0b923dcdab7f43521691f1600af/_posts/LLM/2024-11-25-Paper%20Reading%205%20%20continual%20learning%20%20LLM%201.md)　LLM · 2024-11-25
- N22 [Paper Reading 6 Continual learning LLM2](https://github.com/zuti666/zuti666.github.io/blob/729cf83a7a5dc0b923dcdab7f43521691f1600af/_posts/LLM/2024-11-25-Paper%20Reading%20Note%206%20%20continual%20learning%20%20LLM%202.md)　LLM · 2024-11-25
- N23 [Paper Reading 7 LLM-RAG(Retrieval-Augmented Generation)-survey](https://github.com/zuti666/zuti666.github.io/blob/729cf83a7a5dc0b923dcdab7f43521691f1600af/_posts/LLM/2024-11-27-Paper%20Reading%20Note%207%20LLM%20%20RAG.md)　LLM · 2024-11-27
- N24 [Paper Reading 8 LLM-IR(Information Retrieval)](https://github.com/zuti666/zuti666.github.io/blob/729cf83a7a5dc0b923dcdab7f43521691f1600af/_posts/LLM/2024-11-29-Paper%20Reading%20Note%208%20LLM-%EF%BC%88Information%20Retrieval%EF%BC%89IR.md)　LLM · 2024-11-29
- N25 [Paper Reading 9 LLM- First-stage Retrieval L2R](https://github.com/zuti666/zuti666.github.io/blob/729cf83a7a5dc0b923dcdab7f43521691f1600af/_posts/LLM/2024-11-30-Paper%20Reading%20Note%209%20%20First-stage%20Retrieval%20L2R%20.md)　LLM · 2024-11-30
- N26 [Paper Reading 10 LLM- Continual Learning of Long Topic Sequences in Neural Information Retrieval](https://github.com/zuti666/zuti666.github.io/blob/729cf83a7a5dc0b923dcdab7f43521691f1600af/_posts/LLM/2024-12-1-Paper%20Reading%20Note%2010%20%20Continual%20Learning%20of%20Long%20Topic%20Sequences%20in%20Neural%20Information%20Retrieval%20.md)　LLM · 2024-12-1
- N27 [Paper Reading 11 LLM- Studying Catastrophic Forgetting in Neural  Ranking Models](https://github.com/zuti666/zuti666.github.io/blob/729cf83a7a5dc0b923dcdab7f43521691f1600af/_posts/LLM/2024-12-1-Paper%20Reading%20Note%2011%20Studying%20Catastrophic%20Forgetting%20in%20Neural%20%20Ranking%20Modelsl%20.md)　LLM · 2024-12-1
- N28 [Paper Reading 12 LLM-IR-Transformer Memory as a Differentiable Search Index(DSI)](https://github.com/zuti666/zuti666.github.io/blob/729cf83a7a5dc0b923dcdab7f43521691f1600af/_posts/LLM/2024-12-2-Paper%20Reading%20Note%2012%20Transformer%20Memory%20as%20a%20Differentiable%20Search%20Index%28DSI%29%20.md)　LLM · 2024-12-2
- N29 [MTEB · 运行流程](https://github.com/zuti666/zuti666.github.io/blob/729cf83a7a5dc0b923dcdab7f43521691f1600af/_posts/LLM/2024-12-6-Coding%20-%20mteb-runing.md)　LLM · 2024-12-6
- N30 [MTEB · 代码结构](https://github.com/zuti666/zuti666.github.io/blob/729cf83a7a5dc0b923dcdab7f43521691f1600af/_posts/LLM/2024-12-6-Coding%20-%20mteb.md)　LLM · 2024-12-6
- N31 [Paper Reading 13 RAG- AIGC survey](https://github.com/zuti666/zuti666.github.io/blob/729cf83a7a5dc0b923dcdab7f43521691f1600af/_posts/LLM/2025-1-2-Paper%20Reading%20Note%2013%20%20Retrieval-Augmented%20Generation%20for%20%20AI-Generated%20Content%20.md)　LLM · 2025-1-2
- N32 [Paper Reading 14 RAG- knnLM](https://github.com/zuti666/zuti666.github.io/blob/729cf83a7a5dc0b923dcdab7f43521691f1600af/_posts/LLM/2025-1-2-Paper%20Reading%20Note%2014%20%20RAG%20%E6%96%B9%E6%B3%95%E4%BB%8B%E7%BB%8D%20.md)　LLM · 2025-1-2
- N33 [Paper Reading 15 LLM finetuning and forgetting](https://github.com/zuti666/zuti666.github.io/blob/729cf83a7a5dc0b923dcdab7f43521691f1600af/_posts/LLM/2025-1-6-Paper%20Reading%20Note%2015%20LLM%20fintuning%20and%20forgetting%20Question.md)　LLM · 2025-1-6
- N34 [Paper Reading 15 LLM finetuning and forgetting - Paper List](https://github.com/zuti666/zuti666.github.io/blob/729cf83a7a5dc0b923dcdab7f43521691f1600af/_posts/LLM/2025-1-6-Paper%20Reading%20Note%2015%20LLM%20fintuning%20and%20forgetting-Ppaer%20List.md)　LLM · 2025-1-6
- N35 [Paper Reading 16 LLM finetuning and forgetting - 2 Probing Performance SEQ*](https://github.com/zuti666/zuti666.github.io/blob/729cf83a7a5dc0b923dcdab7f43521691f1600af/_posts/LLM/2025-1-6-Paper%20Reading%20Note%2016%20LLM%20fintuning%20and%20forgetting-2%20SEQ.md)　LLM · 2025-1-6
- N36 [Paper Reading 16 LLM finetuning and forgetting - 3 Experiment Explore](https://github.com/zuti666/zuti666.github.io/blob/729cf83a7a5dc0b923dcdab7f43521691f1600af/_posts/LLM/2025-1-7-Paper%20Reading%20Note%2017%20LLM%20fintuning%20and%20forgetting-3%20Experiment%20Explore.md)　LLM · 2025-1-7
- N37 [Paper Reading 16 LLM finetuning and forgetting - 4 Instruction Finetuning](https://github.com/zuti666/zuti666.github.io/blob/729cf83a7a5dc0b923dcdab7f43521691f1600af/_posts/LLM/2025-1-8-Paper%20Reading%20Note%2018%20%20LLM%20fintuning%20and%20forgetting-4%20Instruction%20Finetuning.md)　LLM · 2025-1-8
- N38 [Paper Reading 16 LLM finetuning and forgetting - 5 Orthogonal subspace](https://github.com/zuti666/zuti666.github.io/blob/729cf83a7a5dc0b923dcdab7f43521691f1600af/_posts/LLM/2025-1-8-Paper%20Reading%20Note%2018%20%20LLM%20fintuning%20and%20forgetting-5%20Orthogonal%20subspace.md)　LLM · 2025-1-8
- N39 [Paper Reading 17 LLM finetuning and forgetting - 6 Flat Minima](https://github.com/zuti666/zuti666.github.io/blob/729cf83a7a5dc0b923dcdab7f43521691f1600af/_posts/LLM/2025-2-21-Paper%20Reading%20Note%2019%20%20LLM%20fintuning%20and%20forgetting-6%20Flat%20Minima%20.md)　LLM · 2025-2-21
- N40 [Hessian Matrix  Analyse](https://github.com/zuti666/zuti666.github.io/blob/729cf83a7a5dc0b923dcdab7f43521691f1600af/_posts/LLM/Hessian%20Matrix%20%20Analyse.md)　LLM · 无日期材料
- N41 [个人总结思考 文本检索](https://github.com/zuti666/zuti666.github.io/blob/729cf83a7a5dc0b923dcdab7f43521691f1600af/_posts/LLM/%E4%B8%AA%E4%BA%BA%E6%80%BB%E7%BB%93%E6%80%9D%E8%80%83%20%E6%96%87%E6%9C%AC%E6%A3%80%E7%B4%A2.md)　LLM · 无日期材料
- N42 [数学基础总结](https://github.com/zuti666/zuti666.github.io/blob/729cf83a7a5dc0b923dcdab7f43521691f1600af/_posts/LLM/%E6%95%B0%E5%AD%A6%E5%9F%BA%E7%A1%80%E6%80%BB%E7%BB%93.md)　LLM · 无日期材料
- N43 [Generalized linear model GLM——Exponential distribution family](https://github.com/zuti666/zuti666.github.io/blob/729cf83a7a5dc0b923dcdab7f43521691f1600af/_posts/math/2022-10-01-%20%E5%B9%BF%E4%B9%89%E7%BA%BF%E6%80%A7%E6%A8%A1%E5%9E%8BGLM.md)　math · 2022-10-01
- N44 [Activation function](https://github.com/zuti666/zuti666.github.io/blob/729cf83a7a5dc0b923dcdab7f43521691f1600af/_posts/math/2023-08-02-%20activation%20function.md)　math · 2023-08-02
- N45 [最小二乘法](https://github.com/zuti666/zuti666.github.io/blob/729cf83a7a5dc0b923dcdab7f43521691f1600af/_posts/math/2023-10-11-%20%E6%9C%80%E5%B0%8F%E4%BA%8C%E4%B9%98%E6%B3%95.md)　math · 2023-10-11
- N46 [概率论、数理统计与信息论](https://github.com/zuti666/zuti666.github.io/blob/729cf83a7a5dc0b923dcdab7f43521691f1600af/_posts/math/2023-10-13-%20%E6%A6%82%E7%8E%87%E8%AE%BA.md)　math · 2023-10-13
- N47 [测度论](https://github.com/zuti666/zuti666.github.io/blob/729cf83a7a5dc0b923dcdab7f43521691f1600af/_posts/math/2023-10-15-%20%E6%B5%8B%E5%BA%A6%E8%AE%BA.md)　math · 2023-10-15
- N48 [集合论1基数—无穷集合元素的个数](https://github.com/zuti666/zuti666.github.io/blob/729cf83a7a5dc0b923dcdab7f43521691f1600af/_posts/math/2024-03-08-%20%E9%9B%86%E5%90%88%E8%AE%BA1%E5%9F%BA%E6%95%B0%20%E4%BB%8E%E9%9B%86%E5%90%88%E5%88%B0%E6%97%A0%E7%A9%B7.md)　math · 2024-03-08
- N49 [集合论2序数—从自然数系统到无穷集合的排序](https://github.com/zuti666/zuti666.github.io/blob/729cf83a7a5dc0b923dcdab7f43521691f1600af/_posts/math/2024-03-10-%20%E9%9B%86%E5%90%88%E8%AE%BA2%E5%BA%8F%E6%95%B0%20%E9%9B%86%E5%90%88%E7%9A%84%E6%8E%92%E5%BA%8F.md)　math · 2024-03-10
- N50 [集合论3 公理化—罗素悖论到集合的公理化定义](https://github.com/zuti666/zuti666.github.io/blob/729cf83a7a5dc0b923dcdab7f43521691f1600af/_posts/math/2024-03-12-%20%E9%9B%86%E5%90%88%E8%AE%BA3%E5%85%AC%E7%90%86%E5%8C%96%20%E7%BD%97%E7%B4%A0%E6%82%96%E8%AE%BA%E5%88%B0%E9%9B%86%E5%90%88%E7%9A%84%E4%B8%A5%E8%B0%A8%E5%AE%9A%E4%B9%89.md)　math · 2024-03-12
- N51 [泛函分析1 简介](https://github.com/zuti666/zuti666.github.io/blob/729cf83a7a5dc0b923dcdab7f43521691f1600af/_posts/math/2024-03-16-%20%20%E6%B3%9B%E5%87%BD%E5%88%86%E6%9E%901%20%E7%AE%80%E4%BB%8B.md)　math · 2024-03-16
- N52 [数据降维与可视化2 - t-SNE](https://github.com/zuti666/zuti666.github.io/blob/729cf83a7a5dc0b923dcdab7f43521691f1600af/_posts/math/2024-11-10-%20%20%E6%95%B0%E6%8D%AE%E9%99%8D%E7%BB%B4%E4%B8%8E%E5%8F%AF%E8%A7%86%E5%8C%962%20t-SNE.md)　math · 2024-11-10
- N53 [数据降维与可视化 3 · UMAP](https://github.com/zuti666/zuti666.github.io/blob/729cf83a7a5dc0b923dcdab7f43521691f1600af/_posts/math/2024-11-11-%20%20%E6%95%B0%E6%8D%AE%E9%99%8D%E7%BB%B4%E4%B8%8E%E5%8F%AF%E8%A7%86%E5%8C%963%20UMAP.md)　math · 2024-11-11
- N54 [数据降维与可视化1 - PCA 主成分分析](https://github.com/zuti666/zuti666.github.io/blob/729cf83a7a5dc0b923dcdab7f43521691f1600af/_posts/math/2024-11-9-%20%20%E6%95%B0%E6%8D%AE%E9%99%8D%E7%BB%B4%E4%B8%8E%E5%8F%AF%E8%A7%86%E5%8C%961%20PCA.md)　math · 2024-11-9
- N55 [Fisher 信息矩阵 1](https://github.com/zuti666/zuti666.github.io/blob/729cf83a7a5dc0b923dcdab7f43521691f1600af/_posts/math/2025-3-30-%20Finsher%E4%BF%A1%E6%81%AF%E7%9F%A9%E9%98%B5.md)　math · 2025-3-30
- N56 [Gibbs distribution](https://github.com/zuti666/zuti666.github.io/blob/729cf83a7a5dc0b923dcdab7f43521691f1600af/_posts/math/2025-5-27-%20Gibbs%20distribution.md)　math · 2025-5-27
- N57 [理解二阶曲率一](https://github.com/zuti666/zuti666.github.io/blob/729cf83a7a5dc0b923dcdab7f43521691f1600af/_posts/math/2025-9-12-%20%E7%90%86%E8%A7%A3%E4%BA%8C%E9%98%B6%E6%9B%B2%E7%8E%871%20%E6%95%B0%E6%8D%AE%20%E6%A8%A1%E5%9E%8B%E4%B8%8E%E6%B1%82%E5%AF%BC.md)　math · 2025-9-12
- N58 [二阶曲率二 KL损失与CE损失一](https://github.com/zuti666/zuti666.github.io/blob/729cf83a7a5dc0b923dcdab7f43521691f1600af/_posts/math/2025-9-12-%20%E7%90%86%E8%A7%A3%E4%BA%8C%E9%98%B6%E6%9B%B2%E7%8E%872%20KL%E6%8D%9F%E5%A4%B1%E4%B8%8ECE%E6%8D%9F%E5%A4%B1md.md)　math · 2025-9-12
- N59 [二阶曲率三 权重二阶泰勒展开](https://github.com/zuti666/zuti666.github.io/blob/729cf83a7a5dc0b923dcdab7f43521691f1600af/_posts/math/2025-9-12-%20%E7%90%86%E8%A7%A3%E4%BA%8C%E9%98%B6%E6%9B%B2%E7%8E%873%20%E6%9D%83%E9%87%8D%20%E4%BA%8C%E9%98%B6%E6%B3%B0%E5%8B%92%E5%B1%95%E5%BC%80.md)　math · 2025-9-12
- N60 [二阶曲率4 二阶泰勒展开 logit空间 - 概率空间 - 损失函数](https://github.com/zuti666/zuti666.github.io/blob/729cf83a7a5dc0b923dcdab7f43521691f1600af/_posts/math/2025-9-12-%20%E7%90%86%E8%A7%A3%E4%BA%8C%E9%98%B6%E6%9B%B2%E7%8E%874%20%20%E4%BA%8C%E9%98%B6%E6%B3%B0%E5%8B%92%E5%B1%95%E5%BC%80%20logit%E7%A9%BA%E9%97%B4-%E6%A6%82%E7%8E%87%E7%A9%BA%E9%97%B4-%E6%8D%9F%E5%A4%B1%E5%87%BD%E6%95%B0.md)　math · 2025-9-12
- N61 [Fisher 信息矩阵 2](https://github.com/zuti666/zuti666.github.io/blob/729cf83a7a5dc0b923dcdab7f43521691f1600af/_posts/math/2025-9-13-%20Finsher%E4%BF%A1%E6%81%AF%E7%9F%A9%E9%98%B52.md)　math · 2025-9-13
- N62 [理解二阶曲率5 二阶泰勒展开 特征空间-logit空间-概率空间-损失函数](https://github.com/zuti666/zuti666.github.io/blob/729cf83a7a5dc0b923dcdab7f43521691f1600af/_posts/math/2025-9-13-%20%E7%90%86%E8%A7%A3%E4%BA%8C%E9%98%B6%E6%9B%B2%E7%8E%875%20%E4%BA%8C%E9%98%B6%E6%B3%B0%E5%8B%92%E5%B1%95%E5%BC%80%20%E7%89%B9%E5%BE%81%E7%A9%BA%E9%97%B4-logit%E7%A9%BA%E9%97%B4-%E6%A6%82%E7%8E%87%E7%A9%BA%E9%97%B4-%E6%8D%9F%E5%A4%B1%E5%87%BD%E6%95%B0.md)　math · 2025-9-13
- N63 [误命名的微调代码片段](https://github.com/zuti666/zuti666.github.io/blob/729cf83a7a5dc0b923dcdab7f43521691f1600af/_posts/math/x80%201def%20_full_finetune%28self%2C%20train_loader%2C%20test_loader%2C%20optimizer%2C%20scheduler%2C%20epochs%292%20%20%20%20%20%20%20%20prog_bar%20%3D%20tqdm%28range%28e.md)　math · 无日期材料
- N64 [特征分析](https://github.com/zuti666/zuti666.github.io/blob/729cf83a7a5dc0b923dcdab7f43521691f1600af/_posts/math/%E7%89%B9%E5%BE%81%E5%88%86%E6%9E%90.md)　math · 无日期材料
- N65 [特征描述 2 · 图像材料](https://github.com/zuti666/zuti666.github.io/blob/729cf83a7a5dc0b923dcdab7f43521691f1600af/_posts/math/%E7%89%B9%E5%BE%81%E6%8F%8F%E8%BF%B02.md)　math · 无日期材料
