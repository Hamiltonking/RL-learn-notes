# Markov process
在随机过程中，**马尔可夫性质（Markov property）**是指一个随机过程在给定现在状态及所有过去状态情况下，其未来状态的条件概率分布仅依赖于当前状态。以离散随机过程为例，假设随机变量 $X_0, X_1, \cdots, X_T$ 构成一个随机过程。这些随机变量的所有可能取值的集合被称为**状态空间（state space）**。如果 $X_{t+1}$ 对于过去状态的条件概率分布仅是 $X_t$ 的一个函数，则

$$p(X_{t+1} = x_{t+1} \mid X_{0:t} = x_{0:t}) = p(X_{t+1} = x_{t+1} \mid X_t = x_t) \tag{2.1}$$

其中，$X_{0:t}$ 表示变量集合 $X_0, X_1, \cdots, X_t$，$x_{0:t}$ 为在状态空间中的状态序列 $x_0, x_1, \cdots, x_t$。

马尔可夫性质也可以描述为给定当前状态时，将来的状态与过去状态是**条件独立**的。如果某一个过程满足马尔可夫性质，那么未来的转移与过去的是独立的，它只取决于现在。马尔可夫性质是所有马尔可夫过程的基础。

## 1.2 马尔可夫链

马尔可夫过程是一组具有马尔可夫性质的随机变量序列 $s_1, \cdots, s_t$，其中下一个时刻的状态 $s_{t+1}$ 只取决于当前状态 $s_t$。我们设状态的历史为 $h_t = \{s_1, s_2, s_3, \ldots, s_t\}$（$h_t$ 包含了之前的所有状态），则马尔可夫过程满足条件：

$$p(s_{t+1} \mid s_t) = p(s_{t+1} \mid h_t) \tag{2.2}$$

从当前 $s_t$ 转移到 $s_{t+1}$，它是直接就等于它之前所有的状态转移到 $s_{t+1}$。

离散时间的Markov过程即为Markov chain

我们可以用**状态转移矩阵（state transition matrix）** $\boldsymbol{P}$ 来描述状态转移 $p(s_{t+1}=s' \mid s_t=s)$：

$$\boldsymbol{P} = \begin{pmatrix} p(s_1 \mid s_1) & p(s_2 \mid s_1) & \cdots & p(s_N \mid s_1) \\ p(s_1 \mid s_2) & p(s_2 \mid s_2) & \cdots & p(s_N \mid s_2) \\ \vdots & \vdots & \ddots & \vdots \\ p(s_1 \mid s_N) & p(s_2 \mid s_N) & \cdots & p(s_N \mid s_N) \end{pmatrix} \tag{2.3}$$

状态转移矩阵类似于**条件概率（conditional probability）**，它表示当我们知道当前我们在状态 $s_t$ 时，到达下面所有状态的概率。所以它的每一行描述的是从一个节点到达所有其他节点的概率。

用初始分布乘上这个矩阵就可以得到下一步的分布


# Markov reward process(MRP)
## 2.1 回报与价值函数

这里我们进一步定义一些概念。**范围（horizon）**是指一个回合的长度（每个回合最大的时间步数）。它是由有限个步数决定的。**回报（return）**可以定义为奖励的逐步叠加，假设时刻 $t$ 后的奖励序列为 $r_{t+1}, r_{t+2}, r_{t+3}, \cdots$，则回报为

$$G_t = r_{t+1} + \gamma r_{t+2} + \gamma^2 r_{t+3} + \gamma^3 r_{t+4} + \ldots + \gamma^{T-t-1} r_T \tag{2.4}$$

其中，$T$ 是最终时刻，$\gamma$ 是折扣因子，越往后得到的奖励，折扣越多。这说明我们更希望得到现有的奖励，对未来的奖励要打折扣。当我们有了回报之后，就可以定义状态的价值了，就是**状态价值函数（state-value function）**。对于马尔可夫奖励过程，状态价值函数被定义成回报的期望，即

$$\begin{aligned} V^t(s) &= \mathbb{E}\left[G_t \mid s_t = s\right] \\ &= \mathbb{E}\left[r_{t+1} + \gamma r_{t+2} + \gamma^2 r_{t+3} + \ldots + \gamma^{T-t-1} r_T \mid s_t = s\right] \end{aligned} \tag{2.5}$$

其中，$G_t$ 是之前定义的**折扣回报（discounted return）**。我们对 $G_t$ 取了一个期望，期望就是从这个状态开始，我们可能获得多大的价值。所以期望也可以看成未来可能获得奖励的当前价值的表现，就是当我们进入某一个状态后，我们现在有多大的价值。

## 2.2 Bellman方程
$$V(s) = \underbrace{R(s)}_{\text{即时奖励}} + \underbrace{\gamma \sum_{s' \in S} p(s' \mid s)\, V(s')}_{\text{未来奖励的折扣总和}} \tag{2.7}$$

其中，$s'$ 可以看成未来的某个状态，$p(s' \mid s)$ 是指从当前状态转移到未来状态的概率。$V(s')$ 代表的是未来某一个状态的价值。我们从当前状态开始，有一定的概率去到未来的所有状态，所以我们要把 $p(s' \mid s)$ 写上去。我们得到了未来状态后，乘一个 $\gamma$，这样就可以把未来的奖励打折扣。$\gamma \sum_{s' \in S} p(s' \mid s)\, V(s')$ 可以看成未来奖励的折扣总和（discounted sum of future reward）。

在推导贝尔曼方程之前，我们先仿照**全期望公式（law of total expectation）**的证明过程来证明：

$$\mathbb{E}[V(s_{t+1}) \mid s_t] = \mathbb{E}[\mathbb{E}[G_{t+1} \mid s_{t+1}] \mid s_t] = \mathbb{E}[G_{t+1} \mid s_t] \tag{2.8}$$

证明：为了符号简洁并且易读，我们去掉下标，令 $s=s_t$，$g'=G_{t+1}$，$s'=s_{t+1}$。我们可以根据条件期望的定义来重写回报的期望为

$$\begin{aligned} \mathbb{E}\left[G_{t+1} \mid s_{t+1}\right] &= \mathbb{E}\left[g' \mid s'\right] \\ &= \sum_{g'} g'\, p\left(g' \mid s'\right) \end{aligned} \tag{2.9}$$

令 $s_t=s$，我们对式 (2.9) 求期望可得

$$\begin{aligned} \mathbb{E}\left[\mathbb{E}\left[G_{t+1} \mid s_{t+1}\right] \mid s_t\right] &= \mathbb{E}\left[\mathbb{E}\left[g' \mid s'\right] \mid s\right] \\ &= \mathbb{E}\left[\sum_{g'} g'\, p\left(g' \mid s'\right) \mid s\right] \\ &= \sum_{s'} \sum_{g'} g'\, p\left(g' \mid s', s\right) p\left(s' \mid s\right) \\ &= \sum_{s'} \sum_{g'} \frac{g'\, p\left(g' \mid s', s\right) p\left(s' \mid s\right) p(s)}{p(s)} \\ &= \sum_{s'} \sum_{g'} \frac{g'\, p\left(g' \mid s', s\right) p\left(s', s\right)}{p(s)} \\ &= \sum_{s'} \sum_{g'} \frac{g'\, p\left(g', s', s\right)}{p(s)} \\ &= \sum_{s'} \sum_{g'} g'\, p\left(g', s' \mid s\right) \\ &= \sum_{g'} \sum_{s'} g'\, p\left(g', s' \mid s\right) \\ &= \sum_{g'} g'\, p\left(g' \mid s\right) \\ &= \mathbb{E}\left[g' \mid s\right] = \mathbb{E}\left[G_{t+1} \mid s_t\right] \end{aligned} \tag{2.10}$$

贝尔曼方程的推导过程如下：

$$
\begin{aligned}
V(s) &= \mathbb{E}\left[G_t \mid s_t = s\right] \\
&= \mathbb{E}\left[r_{t+1} + \gamma r_{t+2} + \gamma^2 r_{t+3} + \ldots \mid s_t = s\right] \\
&= \mathbb{E}\left[r_{t+1} \mid s_t = s\right] + \gamma \mathbb{E}\left[r_{t+2} + \gamma r_{t+3} + \gamma^2 r_{t+4} + \ldots \mid s_t = s\right] \\
&= R(s) + \gamma \mathbb{E}\left[G_{t+1} \mid s_t = s\right] \\
&= R(s) + \gamma \mathbb{E}\left[V(s_{t+1}) \mid s_t = s\right] \\
&= R(s) + \gamma \sum_{s' \in S} p\left(s' \mid s\right) V\left(s'\right)
\end{aligned}
\tag{2.11}
$$

也叫动态规划方程

贝尔曼方程定义了状态之间的迭代关系，即

$$V(s) = R(s) + \gamma \sum_{s' \in S} p\left(s' \mid s\right) V\left(s'\right) \tag{2.12}$$

当我们把贝尔曼方程写成矩阵形式(以所有节点作为向量)后，可以直接求解：

$$
\begin{aligned}
\boldsymbol{V} &= \boldsymbol{R} + \gamma \boldsymbol{P} \boldsymbol{V} \\
\boldsymbol{I}\boldsymbol{V} &= \boldsymbol{R} + \gamma \boldsymbol{P} \boldsymbol{V} \\
(\boldsymbol{I} - \gamma \boldsymbol{P})\boldsymbol{V} &= \boldsymbol{R} \\
\boldsymbol{V} &= (\boldsymbol{I} - \gamma \boldsymbol{P})^{-1} \boldsymbol{R}
\end{aligned}
\tag{2.14}
$$

我们可以直接得到**解析解（analytic solution）**：

$$\boldsymbol{V} = (\boldsymbol{I} - \gamma \boldsymbol{P})^{-1} \boldsymbol{R} \tag{2.15}$$

## 计算MRP迭代过程的奖励算法
把迭代方法用于Large MRP
### 蒙特卡洛算法(Mont Carlo)
用采样方法求均值，随机产生轨迹

### 动态规划
用bellman 方程反复迭代，动态规划的方法基于后继状态价值的估计来更新现在状态价值的估计，根据其他估算值来更新估算值的思想，我们称其为自举(bootstrapping)。


# MDP
相对于马尔可夫奖励过程，马尔可夫决策过程多了**决策**（决策是指动作），其他的定义与马尔可夫奖励过程的是类似的。此外，状态转移也多了一个条件，变成了 $p(s_{t+1}=s' \mid s_t=s, a_t=a)$。未来的状态不仅依赖于当前的状态，也依赖于在当前状态智能体采取的动作。马尔可夫决策过程满足条件：

$$p(s_{t+1} \mid s_t, a_t) = p(s_{t+1} \mid h_t, a_t) \tag{2.16}$$

对于奖励函数，它也多了一个当前的动作，变成了 $R(s_t=s, a_t=a) = \mathbb{E}[r_t \mid s_t=s, a_t=a]$。当前的状态以及采取的动作会决定智能体在当前可能得到的奖励多少。

## 决策过程中的策略
策略定义了在某一个状态应该采取什么样的动作。知道当前状态后，我们可以把当前状态代入策略函数来得到一个概率，即

$$\pi(a \mid s) = p(a_t = a \mid s_t = s) \tag{2.17}$$

对于给定策略，我们可以把概率函数和奖励函数写成MRP的形式

$$P_\pi(s' \mid s) = \sum_{a \in A} \pi(a \mid s)\, p(s' \mid s, a) \tag{2.18}$$

对于奖励函数，我们也可以把动作去掉，这样就会得到类似于马尔可夫奖励过程的奖励函数，即

$$r_\pi(s) = \sum_{a \in A} \pi(a \mid s)\, R(s, a) \tag{2.19}$$

马尔可夫决策过程中的价值函数可定义为

$$V_\pi(s) = \mathbb{E}_\pi\left[G_t \mid s_t = s\right] \tag{2.20}$$

其中，期望基于我们采取的策略。当策略决定后，我们通过对策略进行采样来得到一个期望，计算出它的价值函数。

这里我们另外引入了一个 **Q 函数（Q-function）**。Q 函数也被称为**动作价值函数（action-value function）**。Q 函数定义的是在某一个状态采取某一个动作，它有可能得到的回报的一个期望，即

$$Q_\pi(s, a) = \mathbb{E}_\pi\left[G_t \mid s_t = s, a_t = a\right] \tag{2.21}$$

这里的期望其实也是基于策略函数的。所以我们需要对策略函数进行一个加和，然后得到它的价值。对 Q 函数中的动作进行加和，就可以得到价值函数：

$$V_\pi(s) = \sum_{a \in A} \pi(a \mid s)\, Q_\pi(s, a) \tag{2.22}$$

很显然Q也满足bellman方程$$Q(s, a) = R(s, a) + \gamma \sum_{s' \in S} p\left(s' \mid s, a\right) V\left(s'\right)$$

### **贝尔曼期望方程（Bellman expectation equation）**：

$$V_\pi(s) = \mathbb{E}_\pi\left[r_{t+1} + \gamma V_\pi(s_{t+1}) \mid s_t = s\right] \tag{2.24}$$

对于 Q 函数，我们也可以做类似的分解，得到 Q 函数的贝尔曼期望方程：

$$Q_\pi(s, a) = \mathbb{E}_\pi\left[r_{t+1} + \gamma Q_\pi(s_{t+1}, a_{t+1}) \mid s_t = s, a_t = a\right] \tag{2.25}$$

贝尔曼期望方程定义了当前状态与未来状态之间的关联。

$$V_\pi(s) = \sum_{a \in A} \pi(a \mid s) \left( R(s, a) + \gamma \sum_{s' \in S} p\left(s' \mid s, a\right) V_\pi(s') \right) \tag{2.28}$$

式 (2.28) 代表当前状态的价值与未来状态价值之间的关联。

我们把式 (2.26) 代入式 (2.27) 可得

$$Q_\pi(s, a) = R(s, a) + \gamma \sum_{s' \in S} p\left(s' \mid s, a\right) \sum_{a' \in A} \pi\left(a' \mid s'\right) Q_\pi(s', a') \tag{2.29}$$

式 (2.29) 代表当前时刻的 Q 函数与未来时刻的 Q 函数之间的关联。

式 (2.28) 和式 (2.29) 是贝尔曼期望方程的另一种形式。

## 备份图(backup)
接下来我们介绍**备份（backup）**的概念。备份类似于自举之间的迭代关系，对于某一个状态，它的当前价值是与它的未来价值线性相关的。我们将与图 2.10 类似的图称为**备份图（backup diagram）**或回溯图，因为它们所示的关系构成了更新或备份操作的基础，而这些操作是强化学习方法的核心。这些操作将价值信息从一个状态（或状态-动作对）的后继状态（或状态-动作对）转移回它。每一个空心圆圈代表一个状态，每一个实心圆圈代表一个状态-动作对。

图 2.10 $V_\pi$ 的备份图

```
        $V_\pi(s) \leftarrow s$  (O) 
               / \
              /   \
             /     \
            (●)    (●)     ← 实心圆：状态-动作对 (对应 a)
            / \     / \
           /   \   /   \
          (O)  (O) (O) (O) ← 空心圆：状态 (对应 s')
   $V_\pi(s') \leftarrow s'$
```

如式 (2.30) 所示，这里有两层加和。第一层加和是对叶子节点进行加和，往上备份一层，我们就可以把未来的价值（$s'$ 的价值）备份到黑色的节点。第二层加和是对动作进行加和，得到黑色节点的价值后，再往上备份一层，就会得到根节点的价值，即当前状态的价值。

$$
V_{\pi}(s) = \sum_{a \in A} \pi(a \mid s) \left( R(s, a) + \gamma \sum_{s' \in S} p(s' \mid s, a) V_{\pi}(s') \right) \quad (2.30)
$$

图 2.12 $Q^\pi$ 的备份图

```
     $Q_\pi(s,a) \leftarrow s,a$  (●) 
               / \ 
              /   \ 
             /  r  \
            (O)    (O) ← 空心圆：状态 (对应 s')
            / \     / \
           /   \   /   \
          (●)  (●) (●) (●) ← 实心圆：状态-动作对 (对应 a')
  $Q_\pi(s',a') \leftarrow a'$
```

对于 Q 函数，我们也可以进行这样的一个推导。如图 2.12 所示，现在的根节点是 Q 函数的一个节点。Q 函数对应于黑色的节点。下一时刻的 Q 函数对应于叶子节点，有 4 个黑色的叶子节点。

$$
Q_{\pi}(s, a) = R(s, a) + \gamma \sum_{s' \in S} p(s' \mid s, a) \sum_{a' \in A} \pi(a' \mid s') Q_{\pi}(s', a') \quad (2.34)
$$

## prediction and control
预测（prediction）和控制（control）是马尔可夫决策过程里面的核心问题。

预测（评估一个给定的策略）的输入是马尔可夫决策过程 $<S, A, P, R, \gamma>$ 和策略 $\pi$，输出是价值函数 $V_\pi$。预测是指给定一个马尔可夫决策过程以及一个策略 $\pi$，计算它的价值函数，也就是计算每个状态的价值。

控制（搜索最佳策略）的输入是马尔可夫决策过程 $<S, A, P, R, \gamma>$，输出是最佳价值函数 $V^*$ 和最佳策略 $\pi^*$。控制就是我们去寻找一个最佳的策略，然后同时输出它的最佳价值函数以及最佳策略。

MDP中这俩均可以通过动态规划解决，在rl中，通过解决预测问题来解决控制问题

## DP
动态规划（dynamic programming, DP）适合解决满足**最优子结构（optimal substructure）**和**重叠子问题（overlapping subproblem）**两个性质的问题。最优子结构意味着，问题可以拆分成一个个的小问题，通过解决这些小问题，我们能够组合小问题的答案，得到原问题的答案，即最优的解。重叠子问题意味着，子问题出现多次，并且子问题的解决方案能够被重复使用，我们可以保存子问题的首次计算结果，在再次需要时直接使用。

马尔可夫决策过程是满足动态规划的要求的，在贝尔曼方程里面，我们可以把它分解成递归的结构。

## 马尔可夫决策过程中的策略评估
策略评估就是给定马尔可夫决策过程和策略，评估我们可以获得多少价值，即对于当前策略，我们可以得到多大的价值。我们可以直接把贝尔曼期望备份（Bellman expectation backup），变成迭代的过程，反复迭代直到收敛。这个迭代过程可以看作同步备份（synchronous backup）的过程。

同步备份是指每一次的迭代都会完全更新所有的状态，这对于程序资源的需求特别大。异步备份（asynchronous backup）的思想就是通过某种方式，使得每一次迭代不需要更新所有的状态，因为事实上，很多状态也不需要被更新。

式 (2.39) 是指我们可以把贝尔曼期望备份转换成动态规划的迭代。当我们得到上一时刻的 \(V_t\) 的时候，就可以通过递推的关系推出下一时刻的值。反复迭代，最后 \(V\) 的值就是从 \(V_1\)、\(V_2\) 到最后收敛之后的值 \(V_\pi\)。\(V_\pi\) 就是当前给定的策略 \(\pi\) 对应的价值函数。

$$
V^{t+1}(s) = \sum_{a \in A} \pi(a \mid s) \left( R(s, a) + \gamma \sum_{s' \in S} p(s' \mid s, a) V^t(s') \right) \quad (2.39)
$$

这个公式每一次对于所有的$s \in S$都要做一边以更新，https://cs.stanford.edu/people/karpathy/reinforcejs/gridworld_dp.html是一个例子

策略评估的核心思想就是把如式(2.39) 所示的贝尔曼期望备份反复迭代，然后得到一个收敛的价值函数的值。因为已经给定了策略函数，所以我们可以直接把它简化成一个马尔可夫奖励过程的表达形式，相当于把a去掉

## 马尔可夫决策过程控制
我们可以通过策略迭代和价值迭代来解决马尔可夫决策过程的控制问题。

## 策略迭代
策略迭代由两个步骤组成：策略评估和策略改进（policyimprovement）

当前我们在优化策略π，在优化过程中得到一个最新的策略。我们先保证这个策略不变，然后估计它的价值，即给定当前的策略函数来估计状态价值函数。第二个步骤是策略改进，得到状态价值函数后，我们可以进一步推算出它的Q函数。得到Q函数后，我们直接对Q函数进行最大化，通过在Q 函数做一个贪心的搜索来进一步改进策略($\pi$)。这两个步骤一直在迭代进行。

看我们是如何改进策略的。得到状态价值函数后，我们就可以通过奖励函数以及状态转移函数来计算 Q 函数：

$$
Q_{\pi_i}(s, a) = R(s, a) + \gamma \sum_{s' \in S} p(s' \mid s, a) V_{\pi_i}(s') \quad (2.45)
$$

对于每个状态，策略改进会得到它的新一轮的策略，对于每个状态，我们取使它得到最大值的动作，即

$$
\pi_{i+1}(s) = \arg\max_a Q_{\pi_i}(s, a) \quad (2.46)
$$

如图 2.22 所示，我们可以把 Q 函数看成一个 **Q 表格（Q-table）**：横轴是它的所有状态，纵轴是它的可能的动作。如果我们得到了 Q 函数，Q 表格也就得到了。对于某个状态，每一列里面我们会取最大的值，最大值对应的动作就是它现在应该采取的动作。所以 $\arg\max$ 操作是指在每个状态里面采取一个动作，这个动作是能使这一列的 Q 函数值最大化的动作。

当改进停止后，我们取让 Q 函数值最大化的动作，Q 函数就会直接变成价值函数，即

$$
Q_\pi(s, \pi'(s)) = \max_{a \in A} Q_\pi(s, a) = Q_\pi(s, \pi(s)) = V_\pi(s) \quad (2.47)
$$

我们也就可以得到贝尔曼最优方程（Bellman optimality equation）

$$
V_\pi(s) = \max_{a \in A} Q_\pi(s, a) \quad (2.48)
$$

贝尔曼最优方程表明：最佳策略下的一个状态的价值必须等于在这个状态下采取最好动作得到的回报的期望。

**当马尔可夫决策过程满足贝尔曼最优方程的时候，整个马尔可夫决策过程已经达到最佳的状态。只有当整个状态已经收敛后，我们得到最佳价值函数后，贝尔曼最优方程才会满足。**

满足贝尔曼最优方程后，我们可以采用最大化操作，即

$$
V^*(s) = \max_a Q^*(s, a) \tag{2.49}
$$

当我们取让 Q 函数值最大化的动作对应的值就是当前状态的最佳的价值函数的值。
另外，我们给出 Q 函数的贝尔曼方程

$$
Q^*(s, a) = R(s, a) + \gamma \sum_{s' \in S} p(s' \mid s, a) V^*(s') \tag{2.50}
$$

我们把式 (2.49) 代入式 (2.50) 可得

$$
\begin{aligned}
Q^*(s, a) &= R(s, a) + \gamma \sum_{s' \in S} p(s' \mid s, a) V^*(s') \\
&= R(s, a) + \gamma \sum_{s' \in S} p(s' \mid s, a) \max_{a'} Q^*(s', a')
\end{aligned} \tag{2.51}
$$

我们就可以得到 Q 函数之间的转移。
Q 学习是基于贝尔曼最优方程来进行的，当取 Q 函数值最大的状态（\(\max_{a'} Q^*(s', a')\)）的时候可得

$$
Q^*(s, a) = R(s, a) + \gamma \sum_{s' \in S} p(s' \mid s, a) \max_{a'} Q^*(s', a') \tag{2.52}
$$

我们会在第三章介绍 Q 学习的具体内容。
我们还可以把式 (2.50) 代入式 (2.49) 可得

$$
\begin{aligned}
V^*(s) &= \max_a Q^*(s, a) \\
&= \max_a \mathbb{E}[G_t | s_t = s, a_t = a] \\
&= \max_a \mathbb{E}[r_{t+1} + \gamma G_{t+1} | s_t = s, a_t = a] \\
&= \max_a \mathbb{E}[r_{t+1} + \gamma V^*(s_{t+1}) | s_t = s, a_t = a] \\
&= \max_a \mathbb{E}[r_{t+1}] + \max_a \mathbb{E}[\gamma V^*(s_{t+1}) | s_t = s, a_t = a] \\
&= \max_a R(s, a) + \max_a \gamma \sum_{s' \in S} p(s' \mid s, a) V^*(s') \\
&= \max_a \left( R(s, a) + \gamma \sum_{s' \in S} p(s' \mid s, a) V^*(s') \right)
\end{aligned} \tag{2.53}
$$

我们就可以得到状态价值函数的转移。

## 价值迭代
### **最优性原理定理（principle of optimality theorem）**：
一个策略 $\pi(a|s)$ 在状态 $s$ 达到了最优价值，也就是 $V_\pi(s) = V^*(s)$ 成立，当且仅当对于任何能够从 $s$ 到达的 $s'$，都已经达到了最优价值。也就是对于所有的 $s'$，$V_\pi(s') = V^*(s')$ 恒成立。

也就是说，可以把动态规划问题分为两部分，第一步执行最优动作，第二步执行剩下的最优策略

### 确认性价值迭代（deterministic value iteration）
价值迭代算法的过程如下。

(1) 初始化：令 \(k=1\)，对于所有状态 \(s\)，\(V_0(s)=0\)。

(2) 对于 \(k=1:H\)（\(H\) 是让 \(V(s)\) 收敛所需的迭代次数）
　　(a) 对于所有状态 \(s\)
$$
Q_{k+1}(s, a) = R(s, a) + \gamma \sum_{s' \in S} p(s' \mid s, a) V_k(s') \tag{2.55}
$$
$$
V_{k+1}(s) = \max_a Q_{k+1}(s, a) \tag{2.56}
$$
　　(b) \(k \leftarrow k+1\)。

(3) 在迭代后提取最优策略：
$$
\pi(s) = \arg\max_a \left[ R(s, a) + \gamma \sum_{s' \in S} p(s' \mid s, a) V_{H+1}(s') \right] \tag{2.57}
$$

我们使用价值迭代算法是为了得到最佳的策略 $\pi$。我们可以使用式 (2.54) 进行迭代，迭代多次且收敛后得到的值就是最佳的价值(两次计算后V的差值在一定范围内)。

价值迭代做的工作类似于价值的反向传播，每次迭代做一步传播，所以中间过程的策略和价值函数是没有意义的。而策略迭代的每一次迭代的结果都是有意义的，都是一个完整的策略。