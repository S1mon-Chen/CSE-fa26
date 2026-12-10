# LEC 22：分布式推理中的请求调度（Distributed Inference: Request Scheduling）

> SE3331 / CSE-fa26 · [课程讲义《Distributed Inference: Request Scheduling》][slides]
>
> 页码按 PDF 阅读器计数。全文件共 96 页，第 1 页是目录，后面是 50 张幻灯片及其动画步骤。

假设实例 A 刚处理过一份长文档，显存里还留着它的 KV 缓存。现在 A 有请求排队，另一台运行同一模型的实例 B 空闲。用户接着问这份文档里的一个问题，该送去哪里？送去 A 可以复用文档前缀，送去 B 可以马上开始算。上一讲的引擎调度器决定**一次前向让哪些请求合批**，本讲的全局调度器（router）决定**每个请求交给哪个模型副本**。这个决定既改变排队时间，也改变集群实际要做的计算量。[LEC 21 服务引擎笔记][lec21] · [PDF 第 5–10 页][routing]

## 1. 一次路由会影响哪些指标？

请求依次经历路由、排队、预填充（prefill）和逐 token 解码（decode）。路由器以请求内容和各实例状态为输入，输出一个实例。路由本身也在首个 token 的关键路径上，因此决策开销也算在用户的等待时间里。[PDF 第 9–10 页][metrics]

| 指标 | 怎样计算 | 路由如何影响它 |
| --- | --- | --- |
| TTFT（Time to First Token，首 token 延迟） | 首个输出时刻减去请求到达时刻 | 热点队列拉长等待，前缀命中减少 prefill |
| TPOT（Time per Output Token，平均输出 token 间隔） | 若 $m\ge 2$ 个 token 的输出时刻为 $t_1,\ldots,t_m$，则为 $(t_m-t_1)/(m-1)$ | 同一实例上参与解码的请求越多，一轮前向可能越久，已有用户的输出也会变慢 |
| 吞吐量与容量 | 请求吞吐量按完成请求数/秒计。**容量**是满足延迟服务等级目标（SLO）时，可持续承载的最高请求率 | 一台实例排队、另一台空闲时，即使集群还有算力，热点上的请求也可能先超时 |

## 2. 轮询和最短队列分别能看到什么？

**轮询（Round Robin，RR）只需一个循环指针。** 两个相同实例轮流接收 6 条请求，A 得到 R1、R3、R5，B 得到 R2、R4、R6。若每条都是 200 个 token、耗时 $T$，两边各有 $3T$ 的工作。现在把 R3 改成 1,000 个 token、耗时 $5T$，A 就有 1,400 个 token、共 $7T$，B 仍是 600 个 token、共 $3T$。RR 每次决策只花 $O(1)$ 时间，也无需实例上报，但均分请求数仍可能留下这么大的工作量差距。输入长度在到达时可见，输出长度通常要等生成结束才知道。[PDF 第 19–23 页][rr]

**最短队列（Join-the-Shortest-Queue，JSQ）在每次到达时重新读计数。** 定义 $q_i=\text{等待数}+\text{运行数}$，选择 $q_i$ 最小的实例。在课件的先来先服务（FCFS）例子中，每台一次服务一条请求。R5 在 $3T$ 到达时，A 还在处理长请求 R3，B 刚好空闲。JSQ 让 R5 在 B 立即开始，按 RR 则要在 A 等到 $6T$ 才能开始。[PDF 第 24–31 页][jsq]

计数的依据来自经典排队模型。在泊松到达、服务时间独立且服从相同指数分布、服务器同质的假设下，JSQ 能最小化期望队长和平均响应时间。LLM 请求的剩余工作量差别很大。若 A 只有一条还要 $5T$ 的请求，B 有两条各剩 $T$ 的请求，JSQ 会选 A，新请求却要多等 $3T$。课件展示的 vLLM V1 版本用 `4 × waiting + running` 给实例评分，取最低分，让尚未开始的请求占更高权重。[PDF 第 32–33 页][jsq-theory] · [PDF 第 38 页][jsq-limit]

## 3. 为什么还要知道前缀缓存在哪里？

在只有本地缓存的部署中，实例处理完一段前缀后，可以在 GPU 上保留各层注意力为它算出的键和值（KV）。新提示有 $L$ 个 token，在实例 $i$ 从开头连续命中 $H_i$ 个，就只需为后面的 $L-H_i$ 个位置做 prefill，这些位置仍可读取前缀的 KV。把共享前缀的请求发往持有该 KV 的实例，称为**缓存亲和性**（cache affinity）。因此，同一请求在两台速度相同的机器上也可能需要不同的服务时间。[PDF 第 39 页][kv]

课件让四条同时到达的请求共享系统提示 $S$，此前只有 A 缓存了 $S$。全部发往 A 可以命中四次，代价是 A 一下接到四条，B 空闲。两边各分两条可以摊开排队，但 B 得先重算 $S$。在 16 张 H20 上回放 20 分钟 ChatBot 流量时，给 vLLM 的负载评分加入前缀命中信号，平均命中率从 0.173 升到 0.378，平均 TTFT 降低 84%，TPOT 也降低 17%。反过来，继续提高缓存权重时，命中率只略升，两个实例每 10 秒花在 prefill 上的时间差却明显拉大。[PDF 第 41 页][hit-exp] · [PDF 第 45–46 页][tradeoff]

## 4. 如何把负载和缓存合成一次选择？

路由时可以从实例的定期报告取得队列、批大小等状态，再结合本次请求计算它在各处能命中多少前缀。设 $h_i=H_i/L$ 为命中率，$b_i$ 为归一化到 $[0,1]$ 的负载。课件比较了三种组合方法。[PDF 第 40 页][linear] · [PDF 第 47–52 页][policies]

| 方法 | 怎样选实例 | 代价或失效条件 |
| --- | --- | --- |
| 线性加权（Bailian、Dynamo 等） | 以课件的 Bailian 式评分为例，最小化 $\lambda(1-h_i)+(1-\lambda)b_i$。$\lambda$ 越大，越偏好前缀命中 | 不同业务需要不同权重。课件的 Coder 轨迹上取 0.7，ToolAgent 上取 0.55 表现较好 |
| 阈值分支（AIBrix） | 课件示例在最大与最小批大小之差超过 8 时选负载最小者，否则选前缀命中率最高者 | 越过阈值后，即使某实例缓存了 90% 的前缀，均衡分支也可能把请求发去从头算。阈值同样随工作负载而变 |
| 模拟器预测（llm-d、Mooncake 等） | 用批次、队列及 KV 状态推演请求放到各实例后的延迟。llm-d 示例取预测 TTFT 最短者 | 可以表达排队和缓存的非线性影响。效果取决于模型与硬件上的预测精度，更换部署可能需要重新测量 |

也有混合策略。Preble 先用前缀命中率筛选，筛不到合适实例时退回线性评分。PolyServe 用模拟器预测延迟，在满足 SLO 的候选中选择最忙的实例。[PDF 第 48 页][hybrids]

### 模拟器怎样在 CPU 上预测 GPU 的首 token 时间？

**离散事件模拟**（discrete-event simulation，DES）用最小堆按时间保存事件，时钟直接跳到下一个事件。GPU 忙时到达的请求先入队。一次迭代结束时，模拟器记录输出，调用引擎的合批逻辑选出下一批，再把下次完成事件排在 `当前时刻 + est(batch)`。例如 R1 在时刻 0 到达，R2 在 1 到达。到 2 时 R1 才产出首 token，随后的一轮把 R1 的 decode 和 R2 的 prefill 合批，到 3.5 时 R2 产出首 token。因此 R2 的 TTFT 为 $3.5-1=2.5$ 个时间单位，其中有 1 个单位花在等待上一轮结束。[PDF 第 53–57 页][des] · [PDF 第 62 页][des-llm]

`est(batch)` 来自实测。固定模型后，一次前向经过嵌入层、多层注意力和 MLP、输出层。可以按算子测量不同输入规模的耗时，再加总估计整轮时长。课件在 Apple M5 GPU 上测一个 FP16 MLP，发现内核沿 token 维按 128 行分块，跨过分块边界时耗时会跳升。从 256 种规模中取 32 种拟合，用其余 224 种检验，多项式回归选出的一次直线平均绝对百分比误差为 9.5%，能拟合阶梯形状的随机森林为 5.9%。[PDF 第 65–68 页][profiling]

预测误差会改变实际路由。在 Qwen3-30B 的 ToolAgent 回放中，校准良好的模拟器、调好权重的线性法、校准欠佳的模拟器，其 P99 TTFT（第 99 百分位首 token 延迟）分别为 **15.0、34.6、61.4 秒**。模型或 GPU 变化时，原先的性能模型需要重新验证。[PDF 第 69–71 页][sim-eval]

## 5. LMetric 为什么把两个计数相乘？

LMetric 为每个候选实例计算两个量，选择乘积最小者。[PDF 第 72–75 页][lmetric]

$$
P_i = Q_i + (L-H_i), \qquad
i^* = \operatorname*{arg\,min}_i P_i\, B_i
$$

- **$P_i$ 是路由后仍待预填充的 token 数（P-token）。** $Q_i$ 是实例上已经积压的待算 prefill token，$L-H_i$ 是新请求额外带来的部分。两者相加，既能看到缓存命中，也能看到命中率掩盖的积压。在讲义的指标对比中，两种选法的命中率接近，采用 P-token 时 P95 TTFT 低了 42.8%。[PDF 第 74 页][p-token]
- **$B_i$ 是批大小（batch size），用请求数估计解码负载。** 普通自回归解码每轮通常为每条活跃序列推进一个 token。相同批大小下，各请求的历史 token 总数可能相差很大。把所有历史 token 加起来，难以直接推断一次解码要多久。[PDF 第 75 页][bs]

为什么不用调一个缓存权重？若仍给两项分别乘上 $\lambda$ 和 $1-\lambda$，当 $0<\lambda<1$ 时，每个实例的乘积都只多了同一个正因子 $\lambda(1-\lambda)$，排序完全相同。统一换算计量单位也只会改变这个公共倍数。路由器直接比较两个计数的乘积即可，无需为加法做归一化或为每个工作负载搜索权重。[PDF 第 72–73 页][lmetric]

**如何检验它确实改善了服务？** 课件先在 16 张 NVIDIA H20 上用 Qwen3-30B-A3B 和 Qwen2.5-7B 回放四条真实请求轨迹，逐步提高到达率，比较 vLLM、Dynamo、llm-d、Bailian 和 LMetric 的平均及 P99 TTFT、TPOT。在 ChatBot 轨迹中，LMetric 与其他缓存感知策略的命中率相近，但相较 llm-d，两实例的 prefill 时间差在后段更小。线上灰度实验再将流量按基线占 $2/3$、LMetric 占 $1/3$ 分流，两组各有数百张 GPU，每张 GPU 承担相同的请求率。平均 TTFT 从 **1.86 秒降至 1.14 秒**（降 39%），平均 TPOT 从 **23.1 毫秒降至 11.4 毫秒**（降 51%）。[PDF 第 77–79 页][lmetric-eval]

## 6. Agent 会话改变了什么？

聊天用户边生成边读，Agent 通常等整条回复完成才调用工具，再把工具结果追加到历史并发起下一轮。每次仍是普通的无状态 API 调用，却携带了几乎整个上一轮的上下文。对这类流量，课件以 **SLO 内的 TPS** 衡量集群产出，即只把同时达到 TTFT、TPOT 目标的请求所产生的输出 token 计入分子，再除以观测时长。单位是 token/秒。[PDF 第 80–81 页][agent-goal]

| 轨迹中的观察 | 对调度的含义 |
| --- | --- |
| 聊天轨迹的理想前缀命中率约 54%–62%，Agent 轨迹约有 81%–82% 的 prefill token 可复用。Agent 的复用主要来自同一会话的续轮，其次是共享系统提示 | 假设输入长度固定，命中率从 50% 到 55%，待算 token 相对减少 10%。从 90% 到 95%，待算 token 从原输入的 10% 降到 5%，减少一半 |
| 聊天中约一半复用间隔超过 100 秒，Agent 中约 90% 的复用发生在约 100 秒内 | 工具一返回就可能发出下个请求。续轮到达时，上轮的 KV 很可能还在原实例的显存中 |

这种流量会改变策略排名。讲义的一组 32 实例回放中，LMetric 的负载分布更均匀，但 KV 命中率只有 33%，SLO 内 TPS 为 431。Bailian 的命中率为 58%，SLO 内 TPS 达到 944。对反复使用长历史的会话，失去缓存带来的额外 prefill 足以抵消均衡的收益。[PDF 第 82–84 页][agent-reuse]

## 7. 有了全局 KV 缓存，为什么还要争取本地命中？

全局 KV 存储把各节点的 CPU 内存汇集成共享层，也可以扩展到云存储。一次请求在目标 GPU 上本地命中，可以直接读 KV。若只在全局层命中，可以经 PCIe 或跨机 RDMA 搬入 KV。两层都未覆盖的后缀才需要计算。这样，空闲实例也能复用别处算过的前缀，同时本地命中仍能省去传输时间和带宽。[PDF 第 85 页][global]

在配备完整全局层的 32 实例回放中，纯负载均衡与 Bailian 的**总命中率**分别为 73% 和 75%，SLO 内 TPS 分别为 1,547 和 1,653，差距不足 7%。对每个时间窗口计算「最忙实例负载 / 实例平均负载」，再对各窗口取平均，纯负载均衡为 **1.1**，Bailian 为 **20.7**。纯负载均衡把请求分散到更多实例后，仍可从全局层取回许多本地未命中的 KV，因而保住了大部分复用收益。[PDF 第 86 页][global-eval]

## 8. SMetric 如何安排首轮与续轮？

SMetric 在新会话到来时分散负载，随后让有热缓存的续轮尽量回到原实例。客户端给的会话 ID 可能缺失或冲突，为连接维护一张「会话 → 实例」表又要不断更新、回收。路由器可以从请求携带的消息历史推断轮次，再把**本地命中前缀最长的实例**记为 `prev`，当作上轮去向的线索。这样仍需知道各实例的缓存与负载，却无需保存逐会话映射。[PDF 第 90–92 页][session]

| 收到请求时的情形 | 路由决策 |
| --- | --- |
| 首轮（`turn == 0`），或 `prev` 实际命中长度远低于历史推算值，表明会话缓存可能已被驱逐 | 选择预计 prefill 负载最小的实例。估算时加上该实例的排队工作和本请求在此的 prefill 成本。共享系统提示可从全局层获取 |
| 续轮、缓存仍在，且 `prev` 的预计 TTFT 满足时限 | 留在 `prev`，直接复用本地历史 |
| 续轮、缓存仍在，`prev` 预计超时，但其他实例有望达标 | 回到负载选择规则，让会话迁往较轻的实例 |
| 续轮、缓存仍在，所有实例都预计超时 | 课件伪代码仍选 `prev`，保留本地命中，省去搬运 |

放置首轮时还不知道会话会持续多久，即使起初分得均匀，长会话的续轮也可能逐渐形成热点。路由器用「预计 prefill 工作量 / prefill 速率」估算 TTFT，再与带裕量的 TTFT 目标比较，决定续轮是否留在原实例。[PDF 第 92–93 页][guards]

课件用 **4 台机器 × 每台 8 张 H20，共 32 个实例**实测，在 vLLM 上运行 Qwen3-Coder-30B，以 Mooncake 和 LMCache 提供全局 KV 层。生产轨迹的到达率从 1.0 倍升到 2.0 倍。在约 **1.5 倍**的饱和点，SMetric 的 **SLO 内 TPS 比当时最好的基线高约 15%**。继续加压后，更多请求超出时限，计入的 TPS 反而下降。同页右图用 **384 个实例模拟回放**，比较各策略每个时间窗口的最大负载与平均负载之比，越接近 1 表示越均匀。[PDF 第 94 页][smetric-eval]

## 复习自测

1. **A 有 1 条运行、2 条等待，B 有 4 条运行、0 条等待。JSQ 和课件中的 vLLM V1 分别选谁？** JSQ 比较 $3$ 和 $4$，选 A。加权计数比较 $4\times2+1=9$ 和 $4\times0+4=4$，选 B。
2. **新提示长 1,000 个 token。A 命中 900 个，已有 100 个待算 token，批大小为 8。B 命中 300 个，已有 50 个待算 token，批大小为 2。LMetric 选谁？** A 的得分为 $(100+100)\times8=1600$，B 为 $(50+700)\times2=1500$，选 B。若 A 的积压清空、其他量固定，A 的得分降为 800，选择就会翻转。
3. **10 秒内完成两条 Agent 请求，分别输出 800 和 200 个 token。第一条违反 TPOT 目标，第二条两项延迟均达标。两种 TPS 各是多少？** 总输出 TPS 为 $(800+200)/10=100$，SLO 内 TPS 为 $200/10=20$。增加生成量和增加按时交付的生成量是两个不同目标。

[slides]: ../lectures/LEC-22-Distributed-Inference-Request-Scheduling/distributed-inference-request-scheduling.pdf
[lec21]: ./LEC-21-Inference-Optimizing-the-Serving-Engine.md
[routing]: ../lectures/LEC-22-Distributed-Inference-Request-Scheduling/distributed-inference-request-scheduling.pdf#page=5
[metrics]: ../lectures/LEC-22-Distributed-Inference-Request-Scheduling/distributed-inference-request-scheduling.pdf#page=9
[rr]: ../lectures/LEC-22-Distributed-Inference-Request-Scheduling/distributed-inference-request-scheduling.pdf#page=19
[jsq]: ../lectures/LEC-22-Distributed-Inference-Request-Scheduling/distributed-inference-request-scheduling.pdf#page=24
[jsq-theory]: ../lectures/LEC-22-Distributed-Inference-Request-Scheduling/distributed-inference-request-scheduling.pdf#page=32
[jsq-limit]: ../lectures/LEC-22-Distributed-Inference-Request-Scheduling/distributed-inference-request-scheduling.pdf#page=38
[kv]: ../lectures/LEC-22-Distributed-Inference-Request-Scheduling/distributed-inference-request-scheduling.pdf#page=39
[linear]: ../lectures/LEC-22-Distributed-Inference-Request-Scheduling/distributed-inference-request-scheduling.pdf#page=40
[hit-exp]: ../lectures/LEC-22-Distributed-Inference-Request-Scheduling/distributed-inference-request-scheduling.pdf#page=41
[tradeoff]: ../lectures/LEC-22-Distributed-Inference-Request-Scheduling/distributed-inference-request-scheduling.pdf#page=45
[policies]: ../lectures/LEC-22-Distributed-Inference-Request-Scheduling/distributed-inference-request-scheduling.pdf#page=47
[hybrids]: ../lectures/LEC-22-Distributed-Inference-Request-Scheduling/distributed-inference-request-scheduling.pdf#page=48
[des]: ../lectures/LEC-22-Distributed-Inference-Request-Scheduling/distributed-inference-request-scheduling.pdf#page=53
[des-llm]: ../lectures/LEC-22-Distributed-Inference-Request-Scheduling/distributed-inference-request-scheduling.pdf#page=62
[profiling]: ../lectures/LEC-22-Distributed-Inference-Request-Scheduling/distributed-inference-request-scheduling.pdf#page=65
[sim-eval]: ../lectures/LEC-22-Distributed-Inference-Request-Scheduling/distributed-inference-request-scheduling.pdf#page=69
[lmetric]: ../lectures/LEC-22-Distributed-Inference-Request-Scheduling/distributed-inference-request-scheduling.pdf#page=72
[p-token]: ../lectures/LEC-22-Distributed-Inference-Request-Scheduling/distributed-inference-request-scheduling.pdf#page=74
[bs]: ../lectures/LEC-22-Distributed-Inference-Request-Scheduling/distributed-inference-request-scheduling.pdf#page=75
[lmetric-eval]: ../lectures/LEC-22-Distributed-Inference-Request-Scheduling/distributed-inference-request-scheduling.pdf#page=77
[agent-goal]: ../lectures/LEC-22-Distributed-Inference-Request-Scheduling/distributed-inference-request-scheduling.pdf#page=80
[agent-reuse]: ../lectures/LEC-22-Distributed-Inference-Request-Scheduling/distributed-inference-request-scheduling.pdf#page=82
[global]: ../lectures/LEC-22-Distributed-Inference-Request-Scheduling/distributed-inference-request-scheduling.pdf#page=85
[global-eval]: ../lectures/LEC-22-Distributed-Inference-Request-Scheduling/distributed-inference-request-scheduling.pdf#page=86
[session]: ../lectures/LEC-22-Distributed-Inference-Request-Scheduling/distributed-inference-request-scheduling.pdf#page=90
[guards]: ../lectures/LEC-22-Distributed-Inference-Request-Scheduling/distributed-inference-request-scheduling.pdf#page=92
[smetric-eval]: ../lectures/LEC-22-Distributed-Inference-Request-Scheduling/distributed-inference-request-scheduling.pdf#page=94
