# LEC 21：推理服务引擎优化（Inference: Optimizing the Serving Engine）

> SE3331 / CSE-fa26 · [课程讲义《Distributed inference: optimizing a serving engine》][slides]
>
> 讲义共 117 个 PDF 页面。第 1 页是目录，后面是 48 张幻灯片及其动画步骤。下文页码均按 PDF 阅读器计数。

一个用户已经看到回答的开头，另一个用户刚提交一段很长的提示。前者关心**相邻两个输出 token 的间隔**（time between tokens，TBT，也称 ITL），后者关心**请求到达后要等多久才能看到首个 token**（time to first token，TTFT）。两者共用 GPU 时，新来的长提示可能让前一个用户的输出停顿。服务引擎的**容量**（capacity）是在这两项延迟都满足服务等级目标（SLO）时，系统能持续承受的最高请求到达率，通常用请求数/秒表示。[PDF 第 98 页][metrics]

## 1. 一次前向怎样产生一个 token？

1. **分词与嵌入。** 分词器把文本变成 token ID。讲义把 `She is a hero.` 的 14 个字符（含空格）示意为 5 个 token。实际长度由模型的分词器决定。ID 只是嵌入表的行号，编号相邻也可能语义很远。查出每个 ID 对应的向量后，长度为 $P$ 的提示就变成矩阵 $X\in\mathbb{R}^{P\times D}$，其中 $D$ 是隐藏层宽度。[PDF 第 5–7 页][tokens]
2. **注意力在位置之间传递信息。** 每个位置用本层的三组权重做投影，得到查询 $q_i=x_iW_Q$、键 $k_i=x_iW_K$ 和值 $v_i=x_iW_V$。在讲义的翻译示例里，模型已生成“这只猫坐在”，末位置的查询可以给原文里的 `mat` 较大权重。单个头计算 $A=\operatorname{softmax}_{\mathrm{row}}(QK^\top/\sqrt{d_k}+M)$，再输出 $AV$。$d_k$ 是键的维度，因果掩码 $M$ 让每个位置只看自己及之前的位置。[PDF 第 12–13 页][attention]
3. **前馈网络（FFN）逐个位置处理。** 同一组权重把每一行投影到更宽的空间，经过非线性变换，再投影回 $D$ 维。各行独立，因此来自不同请求的行也能一起做这两次矩阵乘法。[PDF 第 14 页][ffn]
4. **堆叠多层，从末位置采样。** 最后一层的末行乘以词表输出矩阵，得到每个候选 token 的分数（logits）。在普通自回归生成中，每个请求一次前向采样一个 token，并把它作为下一步的输入。讲义的 `She is a` 先生成 `hero`，下一步生成句点，直到遇到结束标记 EOS 或达到长度上限。[PDF 第 21–24 页][generation]

## 2. KV cache 为什么能把解码缩成一行注意力？

假设提示只有 1 个 token，要连续生成 $G$ 个 token，固定层数、头数和模型宽度。若每步都把整个前缀重新送入模型，第 $i$ 次前向有 $i$ 个输入位置。注意力要计算 $\Theta(i^2)$ 对查询与键，FFN 要处理 $i$ 行。累加 $G$ 次，注意力工作量为 $\Theta(G^3)$，FFN 为 $\Theta(G^2)$。重复最多的是那些早已处理过的行。[PDF 第 25–26 页][naive]

**只保存每一层的历史 K、V 就够了。** 因果掩码保证追加 token 不会改变旧位置的隐藏向量。新位置用自己的 $q$ 去匹配包括自己在内的所有 $k$，再取对应 $v$ 的加权和。旧位置的 $q$ 在算完它自己的输出行后就用完了，后续每个新查询却都可能再次读旧位置的 $k,v$。引擎把它们保存在 GPU 显存里，这就是 **KV cache**。[PDF 第 27–32 页][kv]

| 阶段 | 这一轮输入什么 | 每层的工作 | 这一轮得到什么 |
| --- | --- | --- | --- |
| 预填充（prefill） | 首次处理长度为 $P$ 的完整提示 | 计算 $P$ 行因果注意力，共 $P(P+1)/2$ 个可见位置对，工作量为 $\Theta(P^2)$。下一层的 K、V 需要上一层各个位置的输出 | 各层的提示 KV，以及用于采样第一个输出 token 的 logits |
| 解码（decode） | 上一步采样出的 1 个 token，已有 $T$ 个位置的 KV | 计算新位置的 Q、K、V。注意力只算一行，工作量随 $T+1$ 个可见位置线性增长，FFN 也只处理新行 | 把新 K、V 追加到各层缓存，采样下一个 token |

例如 `She is a` 的 prefill 已经能预测 `hero`。下一次前向才为 `hero` 写入 KV，此时它的查询关注 4 个位置。有了缓存，在上面从 1 个 token 开始的算例里，注意力累计只需 $\sum_{i=1}^{G}i=\Theta(G^2)$ 个位置对，FFN 累计只处理 $G$ 行。代价是每条活跃请求都要让随上下文增长的 KV 常驻显存。[PDF 第 36–37 页][phases]

## 3. 合批为什么能提高解码吞吐？

单个请求一次 decode 只带来一个 $D$ 维向量，却要读取整层权重。若有 $B$ 个请求正在解码，可把它们的向量叠成 $X_{\mathrm{batch}}\in\mathbb{R}^{B\times D}$。对一个 $D\times F$ 的 FFN 权重矩阵 $W$，原先的 $B$ 次向量乘矩阵就合成了一次矩阵乘法 $X_{\mathrm{batch}}W$。请求共享模型权重，各自的注意力仍只读取本请求可见的上下文。[PDF 第 38–39 页][batch]

以 BF16（每元素 2 字节）为例，假设单独执行时每次都从高带宽显存（HBM）加载 $W$，合批时可理想地在批内复用一次加载的权重。对这一次线性投影，流量可以直接数出来。[PDF 第 43 页][traffic]

| HBM 流量 | 分别执行 $B$ 次 | 合成一个批次 |
| --- | ---: | ---: |
| 读输入、写输出 | $2B(D+F)$ 字节 | $2B(D+F)$ 字节 |
| 读权重 | $2BDF$ 字节 | $2DF$ 字节 |

两种做法都完成约 $2BDF$ 次浮点运算（一次乘加计两次），合批省去 $2(B-1)DF$ 字节的权重读取。因此，小批量 decode 常受显存带宽限制，增大批量能提高每读一字节所做的运算。讲义对 H100 上 Llama 2 7B 的 FFN 给出的算力与带宽转折点约为 $B=328$，该估算依赖模型形状和硬件。[PDF 第 43 页][traffic]

## 4. 调度器何时让请求进出一个批次？

线上请求陆续到达，提示长度已知，何时生成 EOS 却要运行后才知道。调度器可以独立选择**何时启动一批**，以及**启动后多久可以更换成员**。给凑批设置超时，只改变前一项。[PDF 第 44–45 页][axes]

| 讲义中的策略 | 如何调度 | 对请求和 GPU 的影响 |
| --- | --- | --- |
| 固定大小、请求级（fixed batching） | 凑满 $B$ 条才启动，成员固定到最长请求结束 | 流量小时 GPU 等待凑批。短请求先完成后，空出的槽位也要等整批结束 |
| 满额或超时、请求级（queue-based dynamic batching） | 从首个请求到达开始计时，满 $B$ 条或等满 $\Delta t$ 就启动 | 为凑批而等待的时间有了上限。即使一个请求提前结束，新请求也得等这一批结束 |
| 迭代级（continuous / in-flight batching） | 每次前向结束后，移出已完成请求，按预算让就绪请求加入下一轮 | 课件里的三槽批次依次为 `{A,B,C}`、`{A,B,D}`、`{A,D,E}`。C 和 B 相继结束，D 和 E 各自在下一轮补位 |

迭代级调度由 Orca 等工作用于 LLM 推理。它给调度器每轮补位的机会，实际能补多少还取决于等待队列和可用资源。讲义分别画出了凑满才启动、超时启动和迭代间补位的时间线。[PDF 第 50 页][fixed] · [PDF 第 55 页][timeout] · [PDF 第 61 页][continuous]

**准入要同时算两笔账。** 第一笔是本轮 **token 预算**，限制本轮送去计算的 token 数。第二笔是跨轮占用的 **KV 容量**。以讲义第 62 页的简化策略为例，先为已有 decode 请求的后续增长预留空间。对队首提示长度 $p$、输出上限 $g$ 的新请求，若整段 prefill 一次执行，本轮至少还需 $p$ 个计算名额，KV 预算还需容纳 $p+g$ 个 token 槽。这里按上限做准入记账，实际显存可以按需分配。[PDF 第 62 页][budget]

## 5. PagedAttention 如何让 KV 按需增长？

一个 token 需要多少 KV 显存？设模型有 $L$ 层，每层有 $H_{\mathrm{KV}}$ 个 KV 头，每个头的维度是 $d_h$，每元素占 $b$ 字节。每个位置、每层、每个 KV 头都要各存一份 K 和 V，所以**每 token 的 KV 大小为 $2L H_{\mathrm{KV}}d_h b$ 字节**。讲义给出的 Qwen2.5 数据是 BF16 下整个模型的 KV 总量，张量并行时可以分布在多卡上。这里的 4K 和 32K 分别是 4,096 和 32,768 个位置。[PDF 第 63 页][sizes]

| Qwen2.5 模型 | 每 token 的 KV | 单请求 4K 上下文 | 单请求 32K 上下文 |
| --- | ---: | ---: | ---: |
| 7B | 56 KiB | 224 MiB | 1.75 GiB |
| 32B | 256 KiB | 1 GiB | 8 GiB |
| 72B | 320 KiB | 1.25 GiB | 10 GiB |

若按请求的最大长度一次分配连续空间，请求提前结束会留下已经占住却用不到的槽位，形成**内部碎片**。不同长度的请求陆续释放后，空闲显存可能分散成多个小洞，总量够用却装不下新的连续区间，形成**外部碎片**。讲义引用的实验里，三种 Orca 分配策略中真正存放 token 状态的空间占 KV 显存的 20.4%–38.2%，采用分页的 vLLM 为 96.3%。[PDF 第 64–65 页][fragmentation]

**PagedAttention** 借用操作系统分页的思路。引擎把 HBM 中的 KV 池划成等大的物理块，每条请求有自己的逻辑块序列和块表。对于从 0 编号的位置 $i$、块大小 $s$，查逻辑块 $\lfloor i/s\rfloor$ 得到物理块号，块内偏移为 $i\bmod s$。注意力 kernel 按块表读取有效 K、V 并计算，同一请求可以使用不相邻的物理块。[PDF 第 69 页][paging] · [PDF 第 79 页][block-read]

**跟一次块表更新。** 图中每块装 4 个 token。`The cat sat on` 占满物理块 2，接下来的 `the mat` 占物理块 0 的前两格，因此逻辑块 0、1 分别映射到物理块 2、0。追加 `and`、`it` 时只需依次填满块 0。再追加 `was` 才分配物理块 3，块表变成 `[2, 0, 3]`，各块已填槽数为 `[4, 4, 1]`。等大块池里的任何空块都能用于增长，每条序列只有尾块可能留下至多 $s-1$ 个空槽。[PDF 第 76–85 页][block-example]

## 6. 逐轮调度怎样避免让 GPU 等 CPU？

每轮开始前，CPU 要接收请求、处理上轮结果、检查停止条件、匹配前缀、分配 KV 块并准备批次。如果 `run_batch` 阻塞，GPU 每轮执行完都要等 CPU 做完这些事。课件引用的 A100 / Llama 1.3B / ShareGPT 测量中，CPU 调度占 vLLM v0.5.4 平均迭代时间的 **48.1%**，在 SGLang v0.2.13 中占 **17.4%**。[PDF 第 86–90 页][cpu]

SGLang 的**重叠调度**把 CPU 调度器和 GPU 执行器组成两级流水线。CPU 非阻塞地提交第 $n$ 轮，拿到结果句柄后，在 GPU 执行期间处理第 $n-1$ 轮的结果，并准备下一批。若两级耗时分别是 $t_c,t_g$，理想稳态下的每轮间隔可由 $t_c+t_g$ 缩至 $\max(t_c,t_g)$。[PDF 第 91–96 页][overlap]

**如果 CPU 还没检查第 $n$ 轮是否生成 EOS，怎样提前决定第 $n+1$ 轮的名单？** 课件的实现先假定请求还会继续，将它排入下一轮。实际输入的 token 仍由上一轮采样得到。若随后确认请求已结束，就移出请求，丢弃额外结果。只提前一轮时，每个已结束的请求至多多算一个 token。[PDF 第 97 页][dependency]

## 7. 分块预填充如何缩短输出停顿？

较长的 prefill 能把许多提示位置一起送去做矩阵乘法，往往更受算力限制。小批量 decode 则常有空余算力，却要从 HBM 读取权重和历史 KV。在同一引擎上，早期的 **prefill 优先**策略让新请求较早开始，却可能让正在输出的请求整轮停下来。**decode 优先**若一直等旧请求结束才接收新提示，新用户的 TTFT 会变长，运行中的批次也会越变越小，降低吞吐。[PDF 第 99–104 页][interference]

Sarathi-Serve 的**分块预填充**（chunked prefill）把长提示按 token 顺序切开，每轮先安排已有请求的 decode，再用剩余计算预算处理一段 prefill。后一段能读取前面各段已经写好的 KV，最后一段完成后，新请求才得到首个输出。块大小要让每一轮都能按时交付 decode token。下表从 A 刚收到一个 token 时开始计时，讲义示例的 TBT 目标为 10 ms。[PDF 第 109 页][chunk]

| 调度方式 | 接下来 GPU 执行什么 | A 看到的输出间隔 |
| --- | --- | --- |
| B 的提示整段执行 | 先做 B 的 prefill（16 ms），再做 A、B 的 decode（8 ms） | 下一枚 token 等了 $16+8=24$ ms，超过目标 |
| B 的提示切成两段 | A 的 decode 与 B 的第一段一起做（9 ms），下一轮 A 的 decode 与第二段一起做（9 ms） | A 在第 9、18 ms 各收到一枚 token，两次间隔均为 9 ms |

讲义用 vLLM V1 的简化流程展示了混合批次如何落地。每轮从 `max_num_batched_tokens` 中先给运行中的 decode 请求分配 token（通常每条 1 个），再给等待中的提示分配剩余额度。超出的提示留到后续轮次，调度结果一次交给执行器，GPU 对这个混合批次做一次前向。[PDF 第 111 页][mixed]

**实验图里的“约 5–6 倍”衡量什么？** 在 A100 上回放 ShareGPT4 请求，Llama 2 70B 和 Falcon 180B 各用严格、宽松两档延迟目标。四组实验中，Sarathi-Serve 可持续承载的请求率是 Orca 的 **4.69–6.31 倍**。原论文为相邻 token 间隔的第 99 百分位（P99 TBT）设定上限，并要求中位调度等待不超过 2 秒，以排除队列持续增长的负载。[PDF 第 110 页][capacity] · [Sarathi-Serve 原论文 §5.1、图 11(a)][sarathi]

另一种部署方式是 **Prefill–Decode 分离**。DistServe、Mooncake 把两个阶段交给不同的 GPU 组，各组可以独立扩容。新的开销出现在交接处，prefill 实例需要通过网络把请求的 KV 送到 decode 实例。例如上表中 Qwen2.5-7B 的 32K 上下文就对应 1.75 GiB 的全模型 KV。[PDF 第 112 页][disaggregation]

## 8. 不同请求怎样复用同一段提示？

多轮对话共享聊天历史，少样本提示共享示例，同一问题的多次采样共享整个输入。在模型及位置设置相同的条件下，两个请求从头开始完全相同的 token 序列，在每一层都产生相同的 KV，因为这些位置都看不到后面的分歧。**前缀缓存**（prefix caching）让新请求直接引用命中的 KV 块，只为余下的后缀做 prefill。后缀的查询仍能关注整个前缀。[PDF 第 113–114 页][prefix]

讲义用“我｜是｜A”和“我｜是｜B”演示缓存的生命周期，假设一个 token 占一个块。第一条请求结束后，若再无活跃引用，块的引用计数降为 0，仍可留在显存。第二条请求到来时重新引用“我”“是”两块，只计算“B”。需要分配新块且空闲空间不足时，引擎从零引用的块中按最近最少使用（LRU）顺序淘汰。[PDF 第 115 页][eviction]

| 怎样找到最长连续前缀？ | 查找方法与复用粒度 |
| --- | --- |
| SGLang 的基数树（radix tree） | 公共的 token 或页路径在树中只存一次。沿输入向下走，到第一个分歧点即可得到命中长度及对应块。共享分支由树显式表示 |
| vLLM 的链式块哈希 | 每个块的键由父块哈希、本块 token 等信息确定。从首块起逐块查表，第一次未命中就停止，复用此前连续命中的完整块。两个请求即使末尾一块文本相同，前文不同也会得到不同的链 |

块大小影响可复用的 token 数，前缀的长度和分支分布也影响索引查找开销。比较两种实现时，应在同一请求轨迹上同时看命中多少 token、为查找和维护索引花了多少时间。[PDF 第 116 页][lookup]

## 复习自测

1. **4 个 token 的提示连续生成 3 个输出，用 KV cache 时一个注意力头共需计算多少个可见的查询–键位置对？** Prefill 计算 $1+2+3+4=10$ 对，已经产生第一个输出。随后两步各算一行，分别有 5、6 对，总共 21 对。
2. **每轮预算 128 个 token，32 条活跃请求各需一次普通 decode，新来的 400-token 提示本轮能处理多少？** 假设 KV 空间充足，decode 用去 32 个名额，首段 prefill 可处理 96 个 token，还剩 304 个留给后续轮次。
3. **块大小为 16，一条请求已经写入 33 个 token，需要几个 KV 块？** 需要 3 块。第三块只用一格，尾部还有 15 个空槽。下一步可以直接写入尾块。
4. **两个请求最后一段文字相同，前面的对话不同，能直接共享最后一段的 KV 吗？** 前面的对话会改变后面位置的隐藏向量，进而改变深层的 K、V。可直接复用的是从开头到第一次分歧之前、且已被缓存的那段连续前缀。

[slides]: ../lectures/LEC-21-Inference-Optimizing-the-Serving-Engine/distributed-inference-optimizing-a-serving-engine.pdf
[metrics]: ../lectures/LEC-21-Inference-Optimizing-the-Serving-Engine/distributed-inference-optimizing-a-serving-engine.pdf#page=98
[tokens]: ../lectures/LEC-21-Inference-Optimizing-the-Serving-Engine/distributed-inference-optimizing-a-serving-engine.pdf#page=5
[attention]: ../lectures/LEC-21-Inference-Optimizing-the-Serving-Engine/distributed-inference-optimizing-a-serving-engine.pdf#page=12
[ffn]: ../lectures/LEC-21-Inference-Optimizing-the-Serving-Engine/distributed-inference-optimizing-a-serving-engine.pdf#page=14
[generation]: ../lectures/LEC-21-Inference-Optimizing-the-Serving-Engine/distributed-inference-optimizing-a-serving-engine.pdf#page=21
[naive]: ../lectures/LEC-21-Inference-Optimizing-the-Serving-Engine/distributed-inference-optimizing-a-serving-engine.pdf#page=25
[kv]: ../lectures/LEC-21-Inference-Optimizing-the-Serving-Engine/distributed-inference-optimizing-a-serving-engine.pdf#page=27
[phases]: ../lectures/LEC-21-Inference-Optimizing-the-Serving-Engine/distributed-inference-optimizing-a-serving-engine.pdf#page=36
[batch]: ../lectures/LEC-21-Inference-Optimizing-the-Serving-Engine/distributed-inference-optimizing-a-serving-engine.pdf#page=38
[traffic]: ../lectures/LEC-21-Inference-Optimizing-the-Serving-Engine/distributed-inference-optimizing-a-serving-engine.pdf#page=43
[axes]: ../lectures/LEC-21-Inference-Optimizing-the-Serving-Engine/distributed-inference-optimizing-a-serving-engine.pdf#page=44
[fixed]: ../lectures/LEC-21-Inference-Optimizing-the-Serving-Engine/distributed-inference-optimizing-a-serving-engine.pdf#page=50
[timeout]: ../lectures/LEC-21-Inference-Optimizing-the-Serving-Engine/distributed-inference-optimizing-a-serving-engine.pdf#page=55
[continuous]: ../lectures/LEC-21-Inference-Optimizing-the-Serving-Engine/distributed-inference-optimizing-a-serving-engine.pdf#page=61
[budget]: ../lectures/LEC-21-Inference-Optimizing-the-Serving-Engine/distributed-inference-optimizing-a-serving-engine.pdf#page=62
[sizes]: ../lectures/LEC-21-Inference-Optimizing-the-Serving-Engine/distributed-inference-optimizing-a-serving-engine.pdf#page=63
[fragmentation]: ../lectures/LEC-21-Inference-Optimizing-the-Serving-Engine/distributed-inference-optimizing-a-serving-engine.pdf#page=64
[paging]: ../lectures/LEC-21-Inference-Optimizing-the-Serving-Engine/distributed-inference-optimizing-a-serving-engine.pdf#page=69
[block-read]: ../lectures/LEC-21-Inference-Optimizing-the-Serving-Engine/distributed-inference-optimizing-a-serving-engine.pdf#page=79
[block-example]: ../lectures/LEC-21-Inference-Optimizing-the-Serving-Engine/distributed-inference-optimizing-a-serving-engine.pdf#page=76
[cpu]: ../lectures/LEC-21-Inference-Optimizing-the-Serving-Engine/distributed-inference-optimizing-a-serving-engine.pdf#page=86
[overlap]: ../lectures/LEC-21-Inference-Optimizing-the-Serving-Engine/distributed-inference-optimizing-a-serving-engine.pdf#page=91
[dependency]: ../lectures/LEC-21-Inference-Optimizing-the-Serving-Engine/distributed-inference-optimizing-a-serving-engine.pdf#page=97
[interference]: ../lectures/LEC-21-Inference-Optimizing-the-Serving-Engine/distributed-inference-optimizing-a-serving-engine.pdf#page=99
[chunk]: ../lectures/LEC-21-Inference-Optimizing-the-Serving-Engine/distributed-inference-optimizing-a-serving-engine.pdf#page=109
[mixed]: ../lectures/LEC-21-Inference-Optimizing-the-Serving-Engine/distributed-inference-optimizing-a-serving-engine.pdf#page=111
[capacity]: ../lectures/LEC-21-Inference-Optimizing-the-Serving-Engine/distributed-inference-optimizing-a-serving-engine.pdf#page=110
[sarathi]: https://www.usenix.org/system/files/osdi24-agrawal.pdf#page=12
[disaggregation]: ../lectures/LEC-21-Inference-Optimizing-the-Serving-Engine/distributed-inference-optimizing-a-serving-engine.pdf#page=112
[prefix]: ../lectures/LEC-21-Inference-Optimizing-the-Serving-Engine/distributed-inference-optimizing-a-serving-engine.pdf#page=113
[eviction]: ../lectures/LEC-21-Inference-Optimizing-the-Serving-Engine/distributed-inference-optimizing-a-serving-engine.pdf#page=115
[lookup]: ../lectures/LEC-21-Inference-Optimizing-the-Serving-Engine/distributed-inference-optimizing-a-serving-engine.pdf#page=116
