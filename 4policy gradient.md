# 策略梯度算法
就是把策略参数化，然后通过梯度上升进行优化

策略梯度算法的目标是通过调整演员（策略网络）的参数 \(\theta\)，最大化期望总奖励。演员的策略 \(\pi_\theta\) 是一个神经网络，输入状态 \(s_t\)（如游戏画面），输出动作的概率分布 \(p_\theta(a_t|s_t)\)。智能体与环境交互产生一个轨迹 \(\tau = \{s_1, a_1, s_2, a_2, \dots, s_T, a_T\}\)，其发生的概率为  
\[
p_\theta(\tau) = p(s_1) \prod_{t=1}^T p_\theta(a_t|s_t) \, p(s_{t+1}|s_t, a_t),
\]  
其中 \(p(s_{t+1}|s_t, a_t)\) 由环境决定，不可控。

每场游戏的总奖励为 \(R(\tau)\)（即轨迹中所有即时奖励之和），它是一个随机变量。我们想要最大化的目标是期望奖励：  
\[
\bar{R}_\theta = \mathbb{E}_{\tau \sim p_\theta(\tau)}[R(\tau)] = \sum_\tau R(\tau) p_\theta(\tau).
\]

使用梯度上升更新 \(\theta\)，需要计算 \(\nabla \bar{R}_\theta\)。通过引入 \(\nabla p_\theta(\tau) = p_\theta(\tau) \nabla \log p_\theta(\tau)\)，可得  
\[
\nabla \bar{R}_\theta = \sum_\tau R(\tau) p_\theta(\tau) \nabla \log p_\theta(\tau) = \mathbb{E}_{\tau \sim p_\theta(\tau)}[R(\tau) \nabla \log p_\theta(\tau)].
\]  
由于 \(\nabla \log p_\theta(\tau) = \sum_{t=1}^T \nabla \log p_\theta(a_t|s_t)\)（环境项 \(p(s_1)\) 和 \(p(s_{t+1}|s_t,a_t)\) 与 \(\theta\) 无关，梯度为零），因此上式化为  
\[
\nabla \bar{R}_\theta = \mathbb{E}_{\tau \sim p_\theta(\tau)} \left[ R(\tau) \sum_{t=1}^T \nabla \log p_\theta(a_t|s_t) \right].
\]

实际中无法直接计算期望，而是通过采样 \(N\) 个轨迹 \(\tau^1, \tau^2, \dots, \tau^N\) 来近似：  
\[
\nabla \bar{R}_\theta \approx \frac{1}{N} \sum_{n=1}^N \sum_{t=1}^{T_n} R(\tau^n) \nabla \log p_\theta(a_t^n|s_t^n).
\]  
然后更新参数 \(\theta \leftarrow \theta + \eta \nabla \bar{R}_\theta\)（\(\eta\) 为学习率）。注意，采样得到的数据只用一次，更新后需要重新采样。

从实现角度看，策略梯度类似于带权重的分类问题：目标函数为  
\[
\frac{1}{N} \sum_{n=1}^N \sum_{t=1}^{T_n} R(\tau^n) \log p_\theta(a_t^n|s_t^n),
\]  
即每个动作的对数概率乘以整场游戏的总奖励 \(R(\tau^n)\) 作为权重，然后通过自动微分框架（如PyTorch）计算梯度并更新模型。

# 策略梯度实现技巧
## 添加基线（baseline）
把所有的奖励均减去b，这样可以把低于b的动作的概率变低，高于b的动作概率变高。
\[
\nabla \bar{R}_\theta \approx \frac{1}{N} \sum_{n=1}^N \sum_{t=1}^{T_n} \left( R(\tau^n) - b \right) \nabla \log p_\theta \left( a_t^n \mid s_t^n \right) \tag{4.17}
\]
但是也由公式可以看出，如果b过高会使训练发散

## 分配合适的分数
\[
\nabla \bar{R}_\theta \approx \frac{1}{N} \sum_{n=1}^N \sum_{t=1}^{T_n} R(\tau^n) \nabla \log p_\theta(a_t^n|s_t^n).
\]
这个公式对于一场游戏中的所有动作都分配了同样的奖励加权，这显然不合理，一个游戏中各个动作有好有坏，如果采样足够多可以忽略，但是在采样的次数不够多的情况下，我们要给每一个状态-动作对分配合理的分数，要让大家知道它合理的贡献。

一个做法是计算某个状态-动作对的奖励的时候，不把整场游戏得到的奖励全部加起来，只计算从这个动作执行以后得到的奖励。我们把执行这个动作以后发生的所有奖励加起来，才是这个动作真正的贡献。

分配合适的分数这一技巧可以表达为

\[
\nabla \bar{R}_\theta \approx \frac{1}{N} \sum_{n=1}^N \sum_{t=1}^{T_n} \left( \sum_{t'=t}^{T_n} r_t^{n'} - b \right) \nabla \log p_\theta \left( a_t^n \mid s_t^n \right) \tag{4.19}
\]

原来的权重是整场游戏的奖励的总和，现在改成从某个时刻 \( t \) 开始，假设这个动作是在 \( t \) 开始执行的，从 \( t \) 一直到游戏结束所有奖励的总和才能代表这个动作的好坏。

接下来更进一步，我们把未来的奖励做一个折扣，即

\[
\nabla \bar{R}_\theta \approx \frac{1}{N} \sum_{n=1}^N \sum_{t=1}^{T_n} \left( \sum_{t'=t}^{T_n} \gamma^{t'-t} r_t^{n'} - b \right) \nabla \log p_\theta \left( a_t^n \mid s_t^n \right) \tag{4.20}
\] 

实际上就是这么实现的。b可以是依赖状态（state-dependent）的，事实上 b 通常是一个网络估计出来的，它是一个网络的输出。我们把R−b这一项称为优势函数（advantage function），用$A^\theta (s_t,a_t)$表示，优势函数的意义是，假设我们在某一个状态st 执行某一个动作at，相较于其他可能的动作，at 有多好。优势函数在意的不是绝对的好，而是相对的好，即相对优势（relative advantage）。因为在优势函数中，我们会减去一个基线 b，所以这个动作是相对的好，不是绝对的好。Aθ(st,at) 通常可以由一个网络估计出来，这个网络称为评论员（critic）。其中的$\theta$表示模型$\theta$。

# REINFORCE：蒙特卡洛策略梯度
我们介绍一下策略梯度中最简单的也是最经典的一个算法 REINFORCE。REINFORCE用的是回合更新的方式，它在代码上的处理上是先获取每个步骤的奖励，然后计算每个步骤的未来总奖励Gt，将每个Gt 代入
\[
\nabla \bar{R}_\theta \approx \frac{1}{N} \sum_{n=1}^N \sum_{t=1}^{T_n} G_t^n \nabla \log \pi_\theta \left( a_t^n \mid s_t^n \right) \tag{4.21}
\]

优化每一个动作的输出。所以我们在编写代码时会设计一个函数，这个函数的输入是每个步骤获取的奖励，输出是每一个步骤的未来总奖励。因为未来总奖励可写为

\[
G_t = \sum_{k=t+1}^T \gamma^{k-t-1} r_k \tag{4.22}
\]

\[
= r_{t+1} + \gamma G_{t+1}
\]

即上一个步骤和下一个步骤的未来总奖励的关系如式 (4.22) 所示，所以在代码的计算上，我们是从后往前推，一步一步地往前推，先算 \( G_T \)，然后往前推，一直算到 \( G_1 \)。

伪代码如下

输入：可微调的策略参数 \(\pi(a|s, \theta)\)。

算法参数：步长大小 \(\alpha > 0\)。

初始化的策略参数 \(\theta \in \mathbb{R}^d\)（例如，初始化为0）。

对每一个回合进行循环：

根据 \(\pi(\cdot|\cdot, \theta)\)，生成 \(s_0, a_0, r_0, \cdots, s_{T-1}, r_{T^\alpha}\)。

对一个回合中的每一步进行循环，\(t=0, 1, \cdots, T-1\)：

\[
G_t \leftarrow \sum_{k=t+1}^T \gamma^{k-t-1} r_k; 
\]

\[
\theta \leftarrow \theta + \alpha \gamma^t G^\top \log \pi(a_t | s_t, \theta).
\]
在策略梯度中：  
- 神经网络输入是**状态 \(s_t\)**，输出是动作的概率分布 \(\pi(a|s_t)\)。  
- 我们实际从该分布中**采样**一个动作 \(a_t\)（比如“向右”）。  
- 但我们没有“正确答案”——我们不知道这个动作到底对不对。  
- 不过我们知道执行这个动作之后整局游戏的**总奖励 \(G_t\)**（或者从该时刻开始的未来累积奖励）。  

所以我们可以**把 \(a_t\) 当作一个“伪标签”**，计算交叉熵：  
\[
-\log \pi(a_t|s_t)
\]  
但直接最小化这个交叉熵会**无条件地提高 \(a_t\) 的概率**——不管它好不好。  
于是我们**乘上权重 \(G_t\)**：  
\[
\text{loss} = -G_t \cdot \log \pi(a_t|s_t)
\]  
- 如果 \(G_t > 0\)（动作带来正向收益），最小化 loss 就会提高 \(a_t\) 的概率。  
- 如果 \(G_t < 0\)，最小化 loss 反而会**降低** \(a_t\) 的概率（因为负的权重反转了梯度方向）。  

**所以策略梯度的 loss 可以看作“加权交叉熵”**：权重就是该动作带来的总收益。

对于这个算法，最后得到的损失函数扔给优化器去更新策略

