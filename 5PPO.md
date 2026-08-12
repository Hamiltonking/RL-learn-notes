# 重要性采样
对于一个随机变量，我们通常用概率密度函数来刻画该变量的概率分布特性。具体来说，给定随机变量的一个取值，可以根据概率密度函数来计算该值对应的概率（密度）。反过来，也可以根据概率密度函数提供的概率分布信息来生成随机变量的一个取值，这就是采样。因此，从某种意义上来说，采样是概率密度函数的逆向应用。与根据概率密度函数计算样本点对应的概率值不同，采样过程往往没有那么直接，通常需要根据待采样分布的具体特点来选择合适的采样策略。

假设我们有一个函数f(x)，要计算从分布 p 采样 x，再把x代入f ，得到f(x)。我们该怎么计算f(x) 的期望值呢？假设我们不能对分布p做积分，但可以从分布p采样一些数据$x^i$。把$x^i$代入f(x)，取它的平均值，就可以近似f(x)的期望值。

现在有另外一个问题，假设我们不能从分布 \(p\) 采样数据，只能从另外一个分布 \(q\) 采样数据 \(x\)，\(q\) 可以是任何分布。如果我们从 \(q\) 采样 \(x^i\)，就不能使用式 (5.2)。因为式 (5.2) 是假设 \(x\) 都是从 \(p\) 采样出来的。

$$
\mathbb{E}_{x \sim p}[f(x)] \approx \frac{1}{N} \sum_{i=1}^{N} f(x^i) \tag{5.2}
$$

所以我们做一个修正，期望值 \(\mathbb{E}_{x \sim p}[f(x)]\) 就是 \(\int f(x)p(x)\mathrm{d}x\)，我们对其做如下的变换：

$$
\int f(x)p(x)\mathrm{d}x = \int f(x)\frac{p(x)}{q(x)}q(x)\mathrm{d}x = \mathbb{E}_{x \sim q} \left[ f(x) \frac{p(x)}{q(x)} \right] \tag{5.3}
$$

就可得

$$
\mathbb{E}_{x \sim p}[f(x)] = \mathbb{E}_{x \sim q} \left[ f(x)\frac{p(x)}{q(x)} \right] \tag{5.4}
$$

因为是从q采样数据，所以我们从q采样出来的每一笔数据，都需要乘一个**重要性权重（importance weight）** $p(x)/q(x)$,来修正这两个分布的差异。

重要性采样有一些问题。虽然我们可以把p换成任何的q。但是在实现上，p和q的差距不能太大。差距太大，会有一些问题。比如，虽然式(5.4)成立（式(5.4)左边是f(x)的期望值，它的分布是p，式(5.4)右边是$f(x)*p(x)/q(x) $，的期望值，它的分布是 q），但如果不是计算期望值，而是计算方差，那么会有很大差别。同时，如果差别很大，那么在开始比较少量的采样的时候，会和真实的平均值差距很大，而且方差也不稳定

现在要做的就是就把重要性采样用在异策略的情况中，把同策略训练的算法改成异策略训练的算法。怎么改呢？如式 (5.7) 所示，之前我们用策略 \(\pi_\theta\) 与环境交互，采样出轨迹 \(\tau\)，计算 \(R(\tau)\nabla \log p_\theta(\tau)\)。现在我们不用 \(\theta\) 与环境交互，假设有另外一个策略 \(\pi'_\theta\)，它就是另外一个演员，它的工作是做示范 (demonstration)。

$$
\nabla \bar{R}_\theta = \mathbb{E}_{\tau \sim p_{\theta'}(\tau)} \left[ \frac{p_\theta(\tau)}{p_{\theta'}(\tau)} R(\tau) \nabla \log p_\theta(\tau) \right] \tag{5.7}
$$

\(\theta'\) 的工作是为 \(\theta\) 做示范。它与环境交互，告诉 \(\theta\) 它与环境交互会发生什么事，借此来训练 \(\theta\)。我们要训练的是 \(\theta\)，\(\theta'\) 只负责做示范，负责与环境交互。我们现在的 \(\tau\) 是从 \(\theta'\) 采样出来的，是用 \(\theta'\) 与环境交互。所以采样出来的 \(\tau\) 是从 \(\theta'\) 采样出来的，这两个分布不一样。但没有关系，假设我们本来是从 \(p\) 采样，但发现不能从 \(p\) 采样，所以我们不用 \(\theta\) 与环境交互，可以把 \(p\) 换成 \(q\)，在后面补上一个重要性权重。同理，我们把 \(\theta\) 换成 \(\theta'\) 后，要补上一个重要性权重 \(\frac{p_{\theta}(\tau)}{p_{\theta'}(\tau)}\)。这个重要性权重就是某一个轨迹 \(\tau\) 用 \(\theta\) 算出来的概率除以这个轨迹 \(\tau\) 用 \(\theta'\) 算出来的概率。这一项是很重要的，因为我们要学习的是演员 \(\theta\)，而 \(\theta\) 和 \(\theta'\) 是不太一样的，\(\theta'\) 见到的情形与 \(\theta\) 见到的情形可能不是一样的，所以中间要有一个修正的项。

这样可以多次使用$\theta ' $的采样结果进行训练

实际在做策略梯度的时候，我们并不是给整个轨迹 \(\tau\) 一样的分数，而是将每一个状态-动作对分开来计算。实际更新梯度的过程可写为

$$
\mathbb{E}_{(s_t, a_t) \sim \pi_\theta} \left[ A^\theta (s_t, a_t) \nabla \log p_\theta (a_t | s_t) \right] \tag{5.8}
$$

我们用演员 \(\theta\) 采样出 \(s_t\) 与 \(a_t\)，采样出状态-动作的对，我们会计算这个状态-动作对的优势 (advantage) \(A^\theta (s_t, a_t)\)，就是它有多好。\(A^\theta (s_t, a_t)\) 即用累积奖励减去基线，这一项就是估算出来的。它要估算的是，在状态 \(s_t\) 采取动作 \(a_t\) 是好的还是不好的。接下来在后面乘 \(\nabla \log p_\theta (a_t^n | s_t^n)\)，也就是如果 \(A^\theta (s_t, a_t)\) 是正的，就要增大概率；如果是负的，就要减小概率。

我们可以通过重要性采样把同策略变成异策略，从 \(\theta\) 变成 \(\theta'\)。所以现在 \(s_t, a_t\) 是 \(\theta'\) 与环境交互以后所采样到的数据。但是训练时，要调整的参数是模型 \(\theta\)。因为 \(\theta'\) 与 \(\theta\) 是不同的模型，所以我们要有一个修正的项。这个修正的项，就是用重要性采样的技术，把 \(s_t, a_t\) 用 \(\theta\) 采样出来的概率除以 \(s_t, a_t\) 用 \(\theta'\) 采样出来的概率。

$$
\mathbb{E}_{(s_t, a_t) \sim \pi_{\theta'}} \left[ \frac{p_\theta (s_t, a_t)}{p_{\theta'} (s_t, a_t)} A^\theta (s_t, a_t) \nabla \log p_\theta (a_t | s_t) \right] \tag{5.9}
$$

其中，\(A^\theta (s_t, a_t)\) 有一个上标 \(\theta\)，\(\theta\) 代表 \(A^\theta (s_t, a_t)\) 是演员 \(\theta\) 与环境交互的时候计算出来的。但是实际上从 \(\theta\) 换到 \(\theta'\) 的时候，\(A^\theta (s_t, a_t)\) 应该改成 \(A^{\theta'} (s_t, a_t)\)，为什么呢？\(A(s_t, a_t)\) 这一项是想要估测在某一个状态采取某一个动作，接下来会得到累积奖励的值减去基线的值。我们怎么估计 \(A(s_t, a_t)\)？我们在状态 \(s_t\) 采取动作 \(a_t\)，接下来会得到的奖励的总和，再减去基线就是 \(A(s_t, a_t)\)。之前是 \(\theta\) 与环境交互，所以我们观察到的是 \(\theta\) 可以得到的奖励。但现在是 \(\theta'\) 与环境交互，所以我们得到的这个优势是根据 \(\theta'\) 所估计出来的优势。但我们现在先不要管那么多，就假设 \(A^\theta (s_t, a_t)\) 和 \(A^{\theta'} (s_t, a_t)\) 可能是差不多的。

接下来，我们可以拆解 \(p_\theta (s_t, a_t)\) 和 \(p_{\theta'} (s_t, a_t)\)，即

$$
\begin{aligned}
p_\theta (s_t, a_t) &= p_\theta (a_t | s_t) p_\theta (s_t) \\
p_{\theta'} (s_t, a_t) &= p_{\theta'} (a_t | s_t) p_{\theta'} (s_t)
\end{aligned} \tag{5.10}
$$

于是我们可得

$$
\mathbb{E}_{(s_t, a_t) \sim \pi_{\theta'}} \left[ \frac{p_\theta (a_t | s_t)}{p_{\theta'} (a_t | s_t)} \frac{p_\theta (s_t)}{p_{\theta'} (s_t)} A^{\theta'} (s_t, a_t) \nabla \log p_\theta (a_t | s_t) \right] \tag{5.11}
$$

这里需要做的一件事情是，假设模型是 \(\theta\) 的时候，我们看到 \(s_t\) 的概率，与模型是 \(\theta'\) 的时候，我们看到 \(s_t\) 的概率是一样的，即 \(p_\theta (s_t) = p_{\theta'} (s_t)\)。因为 \(p_\theta (s_t)\) 和 \(p_{\theta'} (s_t)\) 是一样的，所以我们可得

$$
\mathbb{E}_{(s_t, a_t) \sim \pi_{\theta'}} \left[ \frac{p_\theta (a_t | s_t)}{p_{\theta'} (a_t | s_t)} A^{\theta'} (s_t, a_t) \nabla \log p_\theta (a_t | s_t) \right] \tag{5.12}
$$

Q：为什么我们可以假设 \(p_\theta (s_t)\) 和 \(p_{\theta'} (s_t)\) 是一样的？
A：因为我们会看到状态往往与采取的动作是没有太大的关系的。比如我们玩不同的雅达利游戏，其实看到的游戏画面都是差不多的，所以也许不同的 \(\theta\) 对 \(s_t\) 是没有影响的。但更直接的理由就是 \(p_\theta (s_t)\) 很难算，\(p_\theta (s_t)\) 有一个参数 \(\theta\)，它表示的是我们用 \(\theta\) 去与环境交互，计算 \(s_t\) 出现的概率，而这个概率很难算。尤其是如果输入的是图片，同样的 \(s_t\) 可能根本就不会出现第二次。我们根本没有办法估计 \(p_\theta (s_t)\)，所以干脆就无视这个问题。

但是 \(p_\theta (a_t | s_t)\) 很好算，我们有参数 \(\theta\)，它就是一个策略网络。我们输入状态 \(s_t\) 到策略网络中，它会输出每一个 \(a_t\) 的概率。所以我们只要知道 \(\theta\) 和 \(\theta'\) 的参数就可以计算 \(\frac{p_\theta (a_t | s_t)}{p_{\theta'} (a_t | s_t)}\)。

式 (5.12) 是梯度，我们可以从梯度反推原来的目标函数：

$$
\nabla f(x) = f(x) \nabla \log f(x) \tag{5.13}
$$

注意，对 \(\theta\) 求梯度时，\(p_{\theta'} (a_t | s_t)\) 和 \(A^{\theta'} (s_t, a_t)\) 都是常数。

所以实际上，当我们使用重要性采样的时候，要去优化的目标函数为

$$
J^{\theta'} (\theta) = \mathbb{E}_{(s_t, a_t) \sim \pi_{\theta'}} \left[ \frac{p_\theta (a_t | s_t)}{p_{\theta'} (a_t | s_t)} A^{\theta'} (s_t, a_t) \right] \tag{5.14}
$$

# 近端策略优化(Proximal Policy Optimization)
我们在训练的时候，应多加一个约束（constrain）。这个约束是θ 与θ′ 输出的动作的KL散度（KLdivergence），这一项用于衡量θ 与θ′ 的相似程度。我们希望在训练的过程中，学习出的θ与θ′ 越相似越好。

这个约束就好像正则化（regularization）的项（term）一样，它所做的就是希望最后学习出的θ与θ′ 相差不大。

注意，虽然 PPO 的优化目标涉及到了重要性采样，但其只用到了上一轮策略θ′ 的数据。PPO 目标函数中加入了 KL 散度的约束，行为策略θ′ 和目标策略 θ 非常接近，PPO 的行为策略和目标策略可认为是同一个策略，因此PPO是同策略算法。

$$
\begin{aligned}
J_{\text{PPO}}^{\theta'}(\theta) &= J^{\theta'}(\theta) - \beta \text{KL}(\theta, \theta') \\
J^{\theta'}(\theta) &= \mathbb{E}_{(s_t, a_t) \sim \pi_{\theta'}} \left[ \frac{p_\theta (a_t | s_t)}{p_{\theta'} (a_t | s_t)} A^{\theta'} (s_t, a_t) \right]
\end{aligned} \tag{5.15}
$$

PPO 有一个前身：**信任区域策略优化 (trust region policy optimization, TRPO)**。TRPO 可表示为

$$
J_{\text{TRPO}}^{\theta'}(\theta) = \mathbb{E}_{(s_t, a_t) \sim \pi_{\theta'}} \left[ \frac{p_\theta (a_t | s_t)}{p_{\theta'} (a_t | s_t)} A^{\theta'} (s_t, a_t) \right], \quad \text{KL}(\theta, \theta') < \delta \tag{5.16}
$$

TRPO 与 PPO 不一样的地方是约束所在的位置不一样，PPO 直接把约束放到要优化的式子里面，我们就可以用梯度上升的方法去最大化式 (5.15)。但 TRPO 是把 KL 散度当作约束，它希望 \(\theta\) 与 \(\theta'\) 的 KL 散度小于 \(\delta\)。如果我们使用的是基于梯度的优化，有约束是很难处理的。TRPO 是很难处理的，因为它把 KL 散度约束当作一个额外的约束，没有放在目标 (objective) 里面，所以它很难计算。因此我们一般就使用 PPO，而不使用 TRPO。PPO 与 TRPO 的性能差不多，但 PPO 在实现上比 TRPO 容易得多。

KL 散度到底指的是什么？这里我们直接把 KL 散度当作一个函数，输入是 \(\theta\) 与 \(\theta'\)，但并不是把 \(\theta\) 或 \(\theta'\) 当作一个分布，计算这两个分布之间的距离。所谓的 \(\theta\) 与 \(\theta'\) 的距离并不是参数上的距离，而是行为 (behavior) 上的距离。假设我们有两个演员——\(\theta\) 和 \(\theta'\)，所谓参数上的距离就是计算这两组参数有多相似。这里讲的不是参数上的距离，而是它们行为上的距离。我们先代入一个状态 \(s\)，它会对动作的空间输出一个分布。假设我们有 3 个动作，3 个可能的动作就输出 3 个值。行为距离 (behavior distance) 就是，给定同样的状态，输出动作之间的差距。这两个动作的分布都是概率分布，所以我们可以计算这两个概率分布的 KL 散度。把不同的状态输出的这两个分布的 KL 散度的平均值就是我们所指的两个演员间的 KL 散度。

Q：为什么不直接计算 \(\theta\) 和 \(\theta'\) 之间的距离？计算这个距离甚至不用计算 KL 散度，L1 与 L2 的范数 (norm) 也可以保证 \(\theta\) 与 \(\theta'\) 很相似。
A：在做强化学习的时候，之所以我们考虑的不是参数上的距离，而是动作上的距离，是因为很有可能对于演员，参数的变化与动作的变化不一定是完全一致的。有时候参数稍微变了，它可能输出动作的就差很多。或者是参数变很多，但输出的动作可能没有什么改变。所以我们真正在意的是演员的动作上的差距，而不是它们参数上的差距。因此在做 PPO 的时候，所谓的 KL 散度并不是参数的距离，而是动作的距离。

PPO算法有两个主要的变种：**近端策略优化惩罚（PPO-penalty）**和**近端策略优化裁剪（PPO-clip）**

## 近端策略优化惩罚（PPO-penalty）
它先初始化一个策略的参数θ0。在每一个迭代里面，我们用前一个训练的迭代得到的演员的参数θk 与环境交互，采样到大量状态-动作对。根据θk交互的结果，我们估测Aθk(st,at)。我们使用 PPO 的优化公式。但与原来的策略梯度不一样，原来的策略梯度只能更新一次参数，更新完以后，我们就要重新采样数据。但是现在不同，我们用θk 与环境交互，采样到这组数据以后，我们可以让θ更新很多次，想办法最大化目标函数，如式(5.17)所示。这里面的θ更新很多次也没有关系，因为我们已经有重要性采样，所以这些经验，这些状态-动作对是从θk 采样出来的也没有关系。θ可以更新很多次，它与θk 变得不太一样也没有关系，我们可以照样训练θ。

$$
J_{\text{PPO}}^{\theta^k}(\theta) = J^{\theta^k}(\theta) - \beta \text{KL}(\theta, \theta^k) \tag{5.17}
$$

在 PPO 的论文里面还有一个 **自适应 KL 散度 (adaptive KL divergence)**。这里会遇到一个问题，即 \(\beta\) 要设置为多少。这个问题与正则化一样，正则化前面也要乘一个权重，所以 KL 散度前面也要乘一个权重，但 \(\beta\) 要设置为多少呢？我们有一个动态调整 \(\beta\) 的方法。在这个方法里面，我们先设一个可以接受的 KL 散度的最大值。假设优化完式 (5.17) 以后，KL 散度的值太大，这就代表后面惩罚的项 \(\beta \text{KL}(\theta, \theta^k)\) 没有发挥作用，我们就把它增大。另外，我们设一个 KL 散度的最小值。如果优化完式 (5.17) 以后，KL 散度比最小值还要小，就代表后面这一项的效果太强了，我们怕他只优化后一项，使 \(\theta\) 与 \(\theta^k\) 一样，这不是我们想要的，所以我们要减小 \(\beta\)。\(\beta\) 是可以动态调整的，因此我们称之为 **自适应 KL 惩罚 (adaptive KL penalty)**。我们可以总结一下自适应 KL 惩罚：如果 \(\text{KL}(\theta, \theta^k) > \text{KL}_{\max}\)，增大 \(\beta\)；如果 \(\text{KL}(\theta, \theta^k) < \text{KL}_{\min}\)，减小 \(\beta\)。

近端策略优化惩罚可表示为

$$
\begin{aligned}
J_{\text{PPO}}^{\theta^k}(\theta) &= J^{\theta^k}(\theta) - \beta \text{KL}(\theta, \theta^k) \\
J^{\theta^k}(\theta) &\approx \sum_{(s_t, a_t)} \frac{p_\theta(a_t | s_t)}{p_{\theta^k}(a_t | s_t)} A^{\theta^k}(s_t, a_t)
\end{aligned} \tag{5.18}
$$

## 近端策略优化裁剪（PPO-clip）
如果我们觉得计算 KL 散度很复杂，那么还有一个 **PPO2** 算法，PPO2 即近端策略优化裁剪。近端策略优化裁剪的目标函数里面没有 KL 散度，其要最大化的目标函数为

$$
J_{\text{PPO2}}^{\theta^k}(\theta) \approx \sum_{(s_t, a_t)} \min \left( \frac{p_\theta(a_t|s_t)}{p_{\theta^k}(a_t|s_t)} A^{\theta^k}(s_t, a_t), \operatorname{clip} \left( \frac{p_\theta(a_t|s_t)}{p_{\theta^k}(a_t|s_t)}, 1-\varepsilon, 1+\varepsilon \right) A^{\theta^k}(s_t, a_t) \right) \tag{5.19}
$$

其中，
*   操作符 (operator) `min` 是在第一项与第二项里面选择比较小的项。
*   第二项前面有一个裁剪 (clip) 函数，裁剪函数是指，在括号里面有 3 项，如果第一项小于第二项，那就输出 \(1-\varepsilon\)；第一项如果大于第三项，那就输出 \(1+\varepsilon\)。
*   \(\varepsilon\) 是一个超参数，是我们要调整的，可以设置成 0.1 或 0.2。

虽然式 (5.19) 看起来有点儿复杂，但实现起来是比较简单的，因为式 (5.19) 想要做的就是希望 \(p_\theta(a_t|s_t)\) 与 \(p_{\theta^k}(a_t|s_t)\) 比较接近，也就是做示范的模型与实际上学习的模型在优化以后不要差距太大。

怎么让它做到不要差距太大呢？如果 \(A > 0\)，也就是某一个状态-动作对是好的，我们希望增大这个状态-动作对的概率。也就是，我们想让 \(p_\theta(a_t|s_t)\) 越大越好，但它与 \(p_{\theta^k}(a_t|s_t)\) 的比值不可以超过 \(1+\varepsilon\)。如果超过 \(1+\varepsilon\)，就没有好处了。红色的线就是目标函数，我们希望目标函数值越大越好，我们希望 \(p_\theta(a_t|s_t)\) 越大越好。但是 \(\frac{p_\theta(a_t|s_t)}{p_{\theta^k}(a_t|s_t)}\) 只要大过 \(1+\varepsilon\)，就没有好处了。所以在训练的时候，当 \(p_\theta(a_t|s_t)\) 被训练到 \(\frac{p_\theta(a_t|s_t)}{p_{\theta^k}(a_t|s_t)} > 1+\varepsilon\) 时，它就会停止。假设 \(p_\theta(a_t|s_t)\) 比 \(p_{\theta^k}(a_t|s_t)\) 还要小，并且这个优势是正的。因为这个动作是好的，我们希望这个动作被采取的概率越大越好，希望 \(p_\theta(a_t|s_t)\) 越大越好。所以假设 \(p_\theta(a_t|s_t)\) 还比 \(p_{\theta^k}(a_t|s_t)\) 小，那就尽量把它变大，但只要大到 \(1+\varepsilon\) 就好。

如果 \(A < 0\)，也就是某一个状态-动作对是不好的，那么我们希望把 \(p_\theta(a_t|s_t)\) 减小。如果 \(p_\theta(a_t|s_t)\) 比 \(p_{\theta^k}(a_t|s_t)\) 还大，那我们就尽量把它减小，减到 \(\frac{p_\theta(a_t|s_t)}{p_{\theta^k}(a_t|s_t)}\) 是 \(1-\varepsilon\) 的时候停止，此时不用再减得更小。这样的好处就是，我们不会让 \(p_\theta(a_t|s_t)\) 与 \(p_{\theta^k}(a_t|s_t)\) 差距太大。要实现这个其实很简单。