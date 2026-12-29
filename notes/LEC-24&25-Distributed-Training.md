# LEC 24&25 · 分布式训练（Distributed Training）

> CSE-fa26 · Xingda Wei · [课程讲义《Distributed computation: Scaling model (pre)training》][slides]
>
> 下文使用 PDF 阅读器的页码。全文件共 169 页，含目录、71 张编号幻灯片及分步动画。

训练同一个 Transformer，GPU 可能在等三种不同的数据。**数据并行**（Data Parallelism，DP）让不同副本读不同样本，更新前要汇总参数梯度。**流水线并行**（Pipeline Parallelism，PP）把连续的层交给不同设备，前向要等上一段的激活，反向要等下一段传回的梯度。**张量并行**（Tensor Parallelism，TP）让多张卡合算同一层，有时要先加齐各卡的部分和，下一层才能开始。弄清谁在等哪个结果，才能判断哪些计算可以提前、哪些通信可以和计算重叠。[PDF 第 12 页][p12] · [PDF 第 167–168 页][p167]

## 1. 一次参数更新需要多少计算？

令 $\theta$ 为模型参数，$\ell_i(\theta)$ 为第 $i$ 个样本的损失。例如，语言模型读入一段文本后，根据它给真实下一个 token 分配的概率计算损失。一次小批量随机梯度下降（SGD）取含 $B$ 个样本的批次 $\mathcal B$，用学习率 $\eta$ 更新参数。[PDF 第 4–5 页][p4] · [PDF 第 9–11 页][p9]

$$
\theta_{t+1}=\theta_t-\frac{\eta}{B}\sum_{i\in\mathcal B}\nabla_\theta\ell_i(\theta_t).
$$

以线性层为例，讲义开头把每个 token 的输入放在 $X$ 的一列，前向做一次矩阵乘法 $Y=WX$。反向拿到输出梯度 $dY$ 后，要做两次矩阵乘法。**输入梯度** $dX=W^\top dY$ 传给前一层，**权重梯度** $dW=dY\,X^\top$ 留给本层更新。两者都用到 $dY$，彼此没有计算依赖。这一点决定了第 6 节的流水线能怎样调度。[PDF 第 5–6 页][p5]

一次乘加按 2 FLOPs 计，若模型有 $M$ 个参数，一步处理 $q$ 个 token，稠密模型中这些矩阵乘法的计算量约为前向 $2Mq$、反向 $4Mq$。于是，训练总共 $D$ 个 token 的常用估算是 **$6MD$ FLOPs**。

讲义中的缩放定律（scaling law）实验显示，随着模型或训练语料规模增大，测试损失大致按幂律下降。预训练同时增加参数量和 token 数，计算量就随两者的乘积增长。以 Llama 3.1 405B 为例，$6\times405\times10^9\times15.6\times10^{12}\approx3.8\times10^{25}$ FLOPs。即使只考虑计算，按每张 H100 持续达到约 400 TFLOP/s 折算，单卡也要约 **3,000 年**。[PDF 第 7–8 页][p7]

## 2. 数据并行为什么需要 AllReduce？

假设一张卡装得下训练状态。令 $P$ 张卡从相同参数出发，把全局批次均分。每张卡独立做前向和反向，得到本地梯度和 $g_r=\sum_{i\in\mathcal B_r}\nabla_\theta\ell_i(\theta_t)$。虽然每卡只读 $B/P$ 个样本，**$g_r$ 仍与整套参数同形**。一次 AllReduce 对各卡对应元素求和，并把结果交给每张卡。所有副本用 $(\sum_r g_r)/B$ 更新，就能继续从相同权重出发。若本地已取平均且各卡样本数不同，合并时要按各卡样本数加权。[PDF 第 12–15 页][p12]

讲义用一个能放进单卡的 0.5B 参数模型，固定全局批次为 88,000 个 token，估算加卡能省下多少时间。[PDF 第 16–17 页][p16]

| 一步训练的开销 | 计算 | 结果 |
| --- | --- | --- |
| 单卡计算 | $6\times0.5\times10^9\times88{,}000$ FLOPs，按有效吞吐 410 TFLOP/s 折算 | 约 0.64 s |
| 每卡的梯度张量 | 每个参数有一个 2 字节的 BF16 梯度 | 1 GB |
| 同步的时间下界 | 400 Gbit/s 的单向带宽等于 50 GB/s | $1\text{ GB}/(50\text{ GB/s})=20\text{ ms}$ |

固定全局批量，先假设计算均分、同步与计算串行。多卡一步用时为 $T(P)=T_{\mathrm{comp}}/P+T_{\mathrm{sync}}$。到 256 张卡，每卡的计算只剩 2.5 ms。即使同步只花 20 ms，加速比也只有 $640/(2.5+20)\approx28.4$。在这个模型中继续加卡，加速比上限是 $640/20=32$。这是 Amdahl 定律在梯度同步上的体现。后面把同步移进反向传播，就是为了缩短这段额外等待。[PDF 第 17 页][p17]

## 3. 实现 AllReduce 的四种办法

设通信组有 $P$ 张卡，每卡持有 $N$ 字节的稠密梯度，端口每个方向的带宽为 $W$。即使其他卡已经算好它们的贡献，本卡也要接收足以确定 $N$ 字节结果的信息，因此讲义以 **$N/W$** 作为时间下界。以下按等长分段、全双工端口估算，并忽略本地加法耗时。记 $V=(P-1)N/P$，即一张卡持有的一份张量中，属于其他 $P-1$ 张卡的分段大小之和。[PDF 第 18–19 页][p18]

| 方案 | 一次同步怎么做 | 时间由什么决定 |
| --- | --- | --- |
| 集中式参数服务器（Parameter Server，PS） | 所有卡把梯度发给同一台服务器，服务器求和后逐卡发回完整结果 | 服务器先收 $PN$、再发 $PN$ 字节，耗时约 $2PN/W$，随卡数线性增长 |
| 分片参数服务器（Sharded PS） | 将梯度分为 $P$ 段，各卡负责一段，收齐这一段的所有贡献后求和，再分发结果 | 每个阶段，每卡都发送 $V$ 字节并接收 $V$ 字节，两阶段理想用时共 $2V/W$。同时给同一卡发数据的对端可达 $P-1$ 个 |
| 配对交换（Pairwise Exchange） | 每轮更换对端，每卡只从一个对端收、向一个对端发。先用 $P-1$ 轮把贡献送到各段负责人，再用 $P-1$ 轮分发 | 每卡的数据量与分片 PS 相同。若每轮启动开销为 $\alpha$，无链路争用时用时约 $2(P-1)\alpha+2V/W$ |
| 环形 AllReduce（Ring AllReduce） | 各卡排成环，每轮只把一段发给固定后继。第一阶段边转发边累加，第二阶段转发已求好的各段 | 同样有 $2(P-1)$ 轮。按物理拓扑排环可避免多股同向流争抢同一个跨机架端口。忽略启动开销时，用时 $2V/W$，大 $P$ 时接近 $2N/W$ |

集中式 PS 把瓶颈放在一块网卡上。把 PS 分片后，瓶颈可能转移到**扇入（fan-in）**，即同时向一个接收端发送的对端数。讲义引用的 10 Gbit/s RoCE 实验中，每个接收端都收 80 MB，线速传完要 64 ms。扇入达到 15 时又多花约 130 ms，有效吞吐只剩线速的约三分之一。[PDF 第 20–30 页][p20]

配对交换把同时到达的消息排到不同轮次。收集阶段的第 $t$ 轮，卡 $j$ 把第 $(j+t)\bmod P$ 段发给该段的负责人，$t=1,\ldots,P-1$。每个接收端每轮只等一个发送端，扇入降到 1。代价是每轮都要启动通信。当每段的传输时间 $N/(PW)$ 和启动时间 $\alpha$ 相近时，光看总字节数就会低估耗时。[PDF 第 31–35 页][p31] · [配对交换时间线，PDF 第 43 页][p43]

**为什么每卡只收一路，仍会堵在机架之间？** 设机架 A 有卡 0、1，机架 B 有卡 2、3，两架共用一条全双工链路。配对交换的第二轮，$0\to2$ 和 $1\to3$ 都从 A 发往 B，两条流各分到 $W/2$，这一轮用时翻倍。反方向有独立的带宽。若排成 $0\to1\to2\to3\to0$ 的环，每轮只有 $1\to2$ 和 $3\to0$ 跨架，恰好各占一个方向。[跨架配对，PDF 第 55–56 页][p55] · [跨架环形时间线，PDF 第 68 页][p68]

推广到每架 $P/2$ 张卡，只看第一阶段从 A 到 B 的字节数。配对交换时，A 的每张卡都要给 B 的每张卡发一段，合计 $(P/2)^2\times N/P=PN/4$ 字节。按机架排环时，每轮只有一段沿这个方向过架，总共 $(P-1)N/P$ 字节。卡数增加，前者线性增长，后者趋近一份梯度的大小。

## 4. 环上两次传递分别得到了什么？

沿用四卡环，跟踪最后归卡 0 的那一段。第一阶段，这段沿 $1\to2\to3\to0$ 传递，每到一站就加上该站对同一段的贡献。其他三段同时从各自的起点出发。三轮后，**每张卡恰好持有一段完整的和**。第二阶段再用三轮转发已求和的各段，所有卡都能按段拼出完整梯度。这就是 **AllReduce = ReduceScatter + AllGather**。[环形规约示意，PDF 第 61 页][p61] · [PDF 第 76–80 页][p76]

| 集合通信原语 | 开始时每张卡持有 | 结束时每张卡持有 | 环上每卡发送量（接收量相同） |
| --- | --- | --- | --- |
| ReduceScatter | 对全部坐标的本地贡献，$N$ 字节 | 自己负责的全局和分段，$N/P$ 字节 | $(P-1)N/P$ |
| AllGather | 自己独有的一段，$N/P$ 字节 | 全部段拼成的张量，$N$ 字节 | $(P-1)N/P$ |
| AllReduce | 对全部坐标的本地贡献，$N$ 字节 | 所有坐标的全局和，$N$ 字节 | $2(P-1)N/P$ |

环还会改变加法的顺序。浮点加法先对齐指数，再相加并舍入。BF16 和 FP32 都用 8 位指数，对正规数分别只有 8 位和 24 位有效二进制数字。用更容易手算的三位十进制有效数字演示，设 $\oplus$ 表示每次相加后立即舍入，则 $(1.00\oplus0.004)\oplus0.004=1.00$，而 $1.00\oplus(0.004\oplus0.004)=1.01$。**浮点加法不满足结合律。** 一次 AllGather 会把同一段结果复制给各卡，但改变规约顺序后，最终梯度的末位可能改变。[PDF 第 69–75 页][p69]

## 5. 为什么加数据并行副本解决不了单卡显存不足？

普通 DP 在每张卡上复制完整训练状态。按讲义的混合精度 Adam 配置，一个参数要占 **16 字节**。其中 BF16 权重和梯度各占 2 字节，FP32 主权重、Adam 一阶矩和二阶矩各占 4 字节。于是 8B 模型要用 $16+16+96=128$ GB，另需空间保存前向激活。80 GB 的 H100 即使只领到很小的本地批次，仍装不下这些状态。按同一口径，405B 模型的训练状态约为 6.48 TB。[PDF 第 81 页][p81] · [PDF 第 86 页][p86]

讲义显存容量对比图中的红线只计 **BF16 权重**，每个参数占 2 字节。以图中的 2.8T 参数模型为例，光权重就要 5.6 TB，约为单卡 288 GB 的 19.4 倍。混合专家模型（MoE）每个 token 只用到部分专家，估算常驻权重所需的总显存时仍要计入所有专家。[PDF 第 82–83 页][p82]

高带宽内存（HBM）的带宽来自宽接口和短连线。讲义对比 DDR5 的一个 64 位通道（约 51 GB/s）和 HBM4 的一个 2,048 位堆栈（约 2.75 TB/s）。后者把堆叠的 DRAM 放在 GPU 旁边，用硅中介层走毫米级连线。要增加**容量**，则要提高每片 DRAM 的存储密度或增加堆叠层数。电容缩小后电荷更难辨认，封装高度、散热和良率又限制了堆叠。模型并行由此有两种切入点，PP 把不同层分开，TP 把同一层的权重分开。[PDF 第 84–87 页][p84]

## 6. 流水线并行怎样减少 GPU 空等？

PP 把连续若干层放在一个阶段（stage）。前向时，阶段 1 把输出激活交给阶段 2。反向时，阶段 2 把对输入激活的梯度传回阶段 1，各自保留本段的参数梯度。若整批数据作为一个整体通过四段流水线，同一时刻只有一个阶段能处理它，其余卡在等上游或下游，这些空闲时段叫**流水线气泡（bubble）**。[PDF 第 87–94 页][p87]

### 6.1 微批次如何提高流水线利用率？

把一个副本的一批 $B_{\mathrm{rep}}$ 个样本切成 $m=B_{\mathrm{rep}}/b$ 个**微批次（micro-batch）**，每个有 $b$ 个样本。阶段 2 处理微批次 0 时，阶段 1 就可以处理微批次 1。每个微批次都经过完整模型，同一步内累积它们的梯度，整批完成后再更新一次权重。[微批次时间线，PDF 第 100 页][p100]

设各阶段负载均衡，一个微批次在一段上的前向、反向分别用时 $t_f,t_b$。在讲义先做完各微批次前向、再做反向的调度中，忽略传输后，每段的工作时间为 $m(t_f+t_b)$，填充和排空带来的空闲时间为 $(p-1)(t_f+t_b)$，其中 $p$ 为阶段数。读图时要看清气泡比例的**分母**。[PDF 第 103–104 页][p103]

| 所求的量 | 公式 | $p=4,\ m=4$ |
| --- | --- | ---: |
| 讲义的 bubble fraction，空闲时间 / 工作时间 | $(p-1)/m$ | 75% |
| 实际总用时中空闲的比例 | $(p-1)/(m+p-1)$ | 约 42.9% |
| 每段利用率，工作时间 / 总用时 | $m/(m+p-1)$ | 约 57.1% |

增大 $m$ 有两条路。固定 $B_{\mathrm{rep}}$ 而减小 $b$，矩阵乘法可能小到吃不满 GPU。固定 $b$ 而增加 $m$，整批变大，前向要保留更多激活。激活重计算可以在前向释放部分中间结果，代价是反向要重算。更大的批次还可能降低测试精度，讲义讨论的一种解释是更容易进入尖锐的极小值区域。[PDF 第 105–109 页][p105]

减小 $p$ 则意味着每段要装入更多层。以讲义中的 Kimi K3 为例，把 2.8T 个参数平摊到 93 层，每层约 30B 个参数。按每个参数 16 字节算，仅一层训练状态就约 480 GB，超出了单张 288 GB GPU 的容量。对于每段已经能放进显存、但 $p$ 和 $m$ 都不宜再改的模型，还可以调整各项计算的先后顺序。[PDF 第 110–111 页][p110]

### 6.2 Zero Bubble 为什么能推迟计算权重梯度？

看四段流水线的最后两段。GPU 3 的输入 $X$ 就是 GPU 2 的输出，所以 **GPU 2 收到 GPU 3 传回的 $dX$ 就能开始反向**。GPU 3 的 $dW$ 只用于更新自己的权重，可以留到空闲时再算，前提是保留所需的 $X$ 和 $dY$，并在更新前完成梯度累积。[PDF 第 112–116 页][p112]

讲义用 **4 张卡、4 个微批次** 跟踪微批次 0。前向 $F$、计算 $dX$、计算 $dW$ 各需 1 个时间单位，忽略通信。下标表示微批次编号。每张卡都要做 $4\times3=12$ 个单位的工作，朴素调度总用时为 $(4+4-1)(1+2)=21$。

| 调度改动 | GPU 2 和 GPU 3 的时间线 | 整批用时 |
| --- | --- | ---: |
| [等完整反向结束][p112] | GPU 3 从 $t=7$ 开始反向，GPU 2 等到 $t=9$ | 21 |
| [拆开反向，保留原顺序][p113] | GPU 3 在 $t=8$ 已算好 $dX_0$，仍等 $dW_0$ 算完才传 | 21 |
| [算好 $dX$ 就传][p114] | $t=8$ 时 GPU 2 已开始反向，GPU 3 同时算 $dW_0$。三个阶段交界处各省 1 个单位 | 18 |
| [做完 $F_0$ 就开始反向][p115] | GPU 3 在 $t=5$ 传出 $dX_0$，接着算 $dW_0$，把 $F_1$ 推迟到 $t=6$ | 18 |
| [优先做 $F_1$，推迟 $dW_0$][p116] | $t=5$ 时 GPU 2 开始反向，GPU 3 同时做 $F_1$，到 $t=11$ 才开始算 $dW_0$ | **15** |

从 21 降到 18，靠的是尽早传回 $dX$。从 18 降到 15，靠的是把 $dW$ 移到空档，让下一个微批次更早通过。即使采用 Zero Bubble，这个例子里每张卡仍有 $15-12=3$ 个单位空闲。

### 6.3 DualPipe 从两端送入微批次，还能省多少时间？

这组对照改用 **4 张卡、共 8 个微批次**，仍忽略通信。图中 $B$ 表示完整反向，$X$ 和 $W$ 分别表示计算 $dX$ 和 $dW$。三种调度的每卡工作量相同，都是 $8\times(1+1+1)=24$ 个时间单位。

DualPipe 保留反向拆分，在 4 张卡上镜像放置两份模型。微批次 0–3 从 GPU 0 走到 GPU 3，微批次 4–7 从 GPU 3 走到 GPU 0。两组都按 $L_1\to L_2\to L_3\to L_4$ 做前向，所以 GPU 0 同时存放第一份的 $L_1$ 和第二份的 $L_4$。在 $t=0$，两端就能分别开始 $F_0$ 和 $F_4$。[PDF 第 117–124 页][p117]

| 调度 | 每卡工作时间 | 每卡空闲时间 | 整批用时 | 利用率 |
| --- | ---: | ---: | ---: | ---: |
| 朴素 PP，先全部前向再反向 | 24 | 9 | 33 | 72.7% |
| Zero Bubble，单向，推迟部分 $dW$ | 24 | 3 | 27 | 88.9% |
| DualPipe，双向交错 | 24 | 2 | **26** | **92.3%** |

这组对照中，拆分并重排反向省了 **6** 个单位，双向调度又省了 **1** 个单位。代价是多存一份模型，更新前还要合并两份模型中对应权重的梯度。两种调度都假设一张卡能放下完整的层。若一层就装不下，还要在层内切分。[三种调度完成图，PDF 第 125 页][p125] · [PDF 第 126 页][p126]

## 7. 张量并行切哪一维，才需要通信？

讲义从这里起改用**每行一个 token** 的写法。把第 1 节的 $Y=WX$ 整体转置，得到 $Y^\top=X^\top W^\top$，再将转置后的矩阵简记为 $Y=XW$。输入 $X$ 有 $I$ 个 token、每个有 $J$ 个特征，权重 $W$ 把它们映射到 $K$ 个输出特征。[PDF 第 127–128 页][p127]

$$
Y_{ik}=\sum_{j=1}^{J}X_{ij}W_{jk}.
$$

沿 $I$ 或 $K$ 切，每卡都能算完自己负责的点积。沿**求和维** $J$ 切，每卡只能算出点积中的几项。以讲义第 127 页的点积为例，若 GPU 0 算出 $2\times3+1\times4=10$，GPU 1 算出 $(-1)\times1=-1$，两卡还要把部分和相加，才能得到输出 $9$。[三种切法，PDF 第 129–133 页][p129]

| 切分方式 | 卡 $r$ 上的结果 | 下一步需要什么通信 |
| --- | --- | --- |
| ① 沿 $I$ 切 $X$ 的行，复制 $W$（DP） | $X_rW$，部分 token 的全部输出特征 | 本地样本可继续独立前向，更新前再同步权重梯度 |
| ② 沿 $K$ 切 $W$ 的列，复制 $X$（列并行 TP） | $XW_r$，全部 token 的部分输出特征 | 下游能直接用这些列时无需通信。若每卡都要完整 $Y$，用 AllGather 拼接 |
| ③ 沿 $J$ 切 $W$ 的行，对齐 $X$ 的列（行并行 TP） | $X_rW_r$，与 $Y$ 同形的部分和 | $Y=\sum_r X_rW_r$。每卡都要完整 $Y$ 时用 AllReduce，各卡只要一块时用 ReduceScatter |

**MLP 可以先列并行，再行并行。** 第一层权重 $W_1$ 形状为 $H\times F$，按列切。每卡独立得到 $F/P$ 个中间特征，逐元素激活也可本地完成。第二层 $W_2$ 形状为 $F\times H$，按对应的行切，直接使用本卡已有的特征。讲义中 $H=4096$、$F=14336$，两卡各算 7,168 个中间特征，省去了中间的 AllGather。下一个块又从列并行开始，需要完整输入，所以在下投影出口对宽度为 4,096 的部分和做一次 AllReduce。[MLP 切分图，PDF 第 140 页][p140]

**注意力可以按头切。** 在讲义的多头注意力（MHA）示意中，Q、K、V 投影按头切列。32 个头分到两张卡，每卡处理 16 个头，头内的 $QK^\top$、softmax 和与 $V$ 相乘都在本地完成。每个头宽 128，因此每卡持有输出投影 $W_O$ 的 $16\times128=2048$ 行。两卡各得一份部分和，出口同样用 AllReduce 相加。[注意力切分图，PDF 第 147 页][p147]

## 8. 同样是 AllReduce，TP 和 DP 应该走哪条链路？

沿用一个注意力块，隐藏宽度 $H=4096$、TP 为 2。每个副本处理 16 条长度为 8,192 的序列，激活与梯度都用 BF16。下表只计算一次指定的同步，以十进制 GB、MB 计。[PDF 第 148–149 页][p148]

| 比较项 | TP 同步一次前向的输出激活 | DP 同步一次更新的权重梯度 |
| --- | --- | --- |
| 哪些卡相加 | 同一副本、同一层内，两张卡算出的输出部分和 | 不同副本上，持有同一层、同一片权重的卡算出的梯度 |
| 张量有多大 | $16\times8192\times4096\times2$ 字节，约 **1.1 GB** | 按 MHA 示意，QKV 和输出投影共有 $4H^2$ 个参数。每卡持一半，梯度为 $(4H^2/2)\times2$ 字节，约 **67 MB** |
| 环上每卡发多少 | TP 为 2，每卡发送约 1.1 GB，也接收约 1.1 GB | 两个 DP 副本时每卡发送约 67 MB。副本数很大时，每卡发送量趋近 **134 MB**，接收量相同 |
| 谁必须等 | 下一块要用完整激活，前向的依赖链经过这次同步 | 该层梯度累积完成即可发起同步，参数更新前需要结果 |

讲义用 MHA 简化计算。Llama 3 8B 实际用分组查询注意力（GQA），32 个查询头共享 8 个 KV 头。QKV 投影从 $3H^2$ 减到 $1.5H^2$ 个参数，连同 $W_O$ 共约 42M 个参数。按同样的两卡切分，DP 每卡的梯度张量约为 **42 MB**。输出宽度仍为 $H$，TP 的输出同步仍约 **1.1 GB**。[PDF 第 147–149 页][p147]

**DP 的通信可以和反向计算重叠。** 第 4 层的 $dW_4$ 累积完，网络就能开始同步它，GPU 同时用 $dX_4$ 算第 3 层的反向。图中前三次同步都在后续反向计算期间完成，只有第 1 层的 AllReduce 让更新多等了一段时间。重叠减少的是这段额外等待（exposed communication），传输的字节数不变。结合 Zero Bubble 看，如果把某层最后一份 $dW$ 推迟到整步末尾，这一层的 DP 同步也就失去了和反向计算重叠的机会。[反向与通信重叠图，PDF 第 156 页][p156]

讲义的 H100 集群在节点内用 NVLink，单卡双向合计 900 GB/s，**单向 450 GB/s**。节点间用 RDMA 网卡，400 Gbit/s 即**单向 50 GB/s**。把 TP 组放在节点内，可让下一个算子尽早拿到激活。DP 副本间的梯度走跨节点网络，并与反向计算重叠。在上例中，仅按字节数除以单向带宽估算，1.1 GB 走 NVLink 约 2.4 ms，走网卡约 22 ms。[PDF 第 157 页][p157]

## 9. 八张 GPU 怎样组成三维并行？

讲义的 32 层模型取 $\mathrm{TP}=2$、$\mathrm{PP}=2$、$\mathrm{DP}=2$，共用 $2\times2\times2=8$ 张卡。下表把物理卡连续编号。每个单元格内的两张卡共同持有该段各层的权重，两行处理不同序列。[PDF 第 158–167 页][p158]

| 数据并行副本 | 流水线第 1 段，层 1–16 | 流水线第 2 段，层 17–32 |
| --- | --- | --- |
| 副本 0，序列 0–15 | GPU 0、1 各持一片 | GPU 2、3 各持一片 |
| 副本 1，序列 16–31 | GPU 4、5 各持一片 | GPU 6、7 各持一片 |

跟踪 GPU 0 的一次更新，就能认出它的三个通信对象。**层内**，它和 GPU 1 合并同一份输入算出的输出部分和（TP）。**阶段间**，层 16 的激活交给同一行的第二段，反向时从那里接回激活梯度（PP）。**副本间**，GPU 0 和 GPU 4 汇总相同权重分片在两批序列上的梯度（DP），再用相同结果各自更新这片权重。[训练步完成图，PDF 第 167 页][p167]

## 复习自测

1. **4 张卡，梯度 1 GB，单向带宽 50 GB/s。无争用且忽略启动开销时，环形 AllReduce 要 20、30 还是 40 ms？** 每段 0.25 GB，每轮同时发送、接收一段，耗时 5 ms。规约和分发各三轮，共 **30 ms**。20 ms 是前述下界。
2. **8 段流水线只有 4 个微批次，讲义的气泡比例可以超过 100% 吗？** 可以。空闲时间相对工作时间为 $7/4=175\%$，相对总用时为 $7/(7+4)\approx63.6\%$。两者描述同一条时间线。
3. **GPU 3 已经传回微批次 0 的 $dX_0$，能立刻释放该微批次的输入 $X_0$ 吗？** 若 $dW_0$ 尚未计算且不打算重算激活，就要保留 $X_0$。GPU 2 已能继续反向，GPU 3 稍后仍要用 $dY_0 X_0^\top$ 算权重梯度。
4. **四卡、8 个微批次的 DualPipe 用了 26 个时间单位，能套用 $(p-1)/m$ 算气泡比例吗？** 该公式假设先做完所有前向再做反向。这里每卡工作 $8\times3=24$ 个单位，空闲 2 个单位。按讲义的分母，气泡比例为 $2/24\approx8.3\%$。
5. **行并行层算出两份部分和，下一层每卡只用一半输出，能省去哪一步？** 用 ReduceScatter 合并并分片，省去 AllGather。在两卡环上，每卡发送量从 $N$ 降到 $N/2$。直接拼接部分和会漏掉另一张卡对同一元素的贡献。
6. **在第 8 节的 MHA 算例中，序列长度加倍，哪一个 AllReduce 的张量变大？** TP 的输出激活包含的 token 数翻倍，张量从 1 GiB 增到 2 GiB（约 2.15 GB）。权重形状固定，DP 的梯度分片仍约 67 MB。
7. **在八卡布局中，如果 GPU 0 和 GPU 1 对各自的参数梯度做 DP 求和，会发生什么？** 两张卡持有的是不同权重分片，对应元素代表不同参数。GPU 0 应和 GPU 4 汇总参数梯度。GPU 0 和 GPU 1 在前向输出投影处可以相加的是同一输出坐标的部分和。

[slides]: ../lectures/LEC-24&25-Distributed-Training/distributed-computation-scaling-model-pre-training.pdf
[p4]: ../lectures/LEC-24&25-Distributed-Training/distributed-computation-scaling-model-pre-training.pdf#page=4
[p5]: ../lectures/LEC-24&25-Distributed-Training/distributed-computation-scaling-model-pre-training.pdf#page=5
[p7]: ../lectures/LEC-24&25-Distributed-Training/distributed-computation-scaling-model-pre-training.pdf#page=7
[p9]: ../lectures/LEC-24&25-Distributed-Training/distributed-computation-scaling-model-pre-training.pdf#page=9
[p12]: ../lectures/LEC-24&25-Distributed-Training/distributed-computation-scaling-model-pre-training.pdf#page=12
[p16]: ../lectures/LEC-24&25-Distributed-Training/distributed-computation-scaling-model-pre-training.pdf#page=16
[p17]: ../lectures/LEC-24&25-Distributed-Training/distributed-computation-scaling-model-pre-training.pdf#page=17
[p18]: ../lectures/LEC-24&25-Distributed-Training/distributed-computation-scaling-model-pre-training.pdf#page=18
[p20]: ../lectures/LEC-24&25-Distributed-Training/distributed-computation-scaling-model-pre-training.pdf#page=20
[p31]: ../lectures/LEC-24&25-Distributed-Training/distributed-computation-scaling-model-pre-training.pdf#page=31
[p43]: ../lectures/LEC-24&25-Distributed-Training/distributed-computation-scaling-model-pre-training.pdf#page=43
[p55]: ../lectures/LEC-24&25-Distributed-Training/distributed-computation-scaling-model-pre-training.pdf#page=55
[p61]: ../lectures/LEC-24&25-Distributed-Training/distributed-computation-scaling-model-pre-training.pdf#page=61
[p68]: ../lectures/LEC-24&25-Distributed-Training/distributed-computation-scaling-model-pre-training.pdf#page=68
[p69]: ../lectures/LEC-24&25-Distributed-Training/distributed-computation-scaling-model-pre-training.pdf#page=69
[p76]: ../lectures/LEC-24&25-Distributed-Training/distributed-computation-scaling-model-pre-training.pdf#page=76
[p81]: ../lectures/LEC-24&25-Distributed-Training/distributed-computation-scaling-model-pre-training.pdf#page=81
[p82]: ../lectures/LEC-24&25-Distributed-Training/distributed-computation-scaling-model-pre-training.pdf#page=82
[p84]: ../lectures/LEC-24&25-Distributed-Training/distributed-computation-scaling-model-pre-training.pdf#page=84
[p86]: ../lectures/LEC-24&25-Distributed-Training/distributed-computation-scaling-model-pre-training.pdf#page=86
[p87]: ../lectures/LEC-24&25-Distributed-Training/distributed-computation-scaling-model-pre-training.pdf#page=87
[p100]: ../lectures/LEC-24&25-Distributed-Training/distributed-computation-scaling-model-pre-training.pdf#page=100
[p103]: ../lectures/LEC-24&25-Distributed-Training/distributed-computation-scaling-model-pre-training.pdf#page=103
[p105]: ../lectures/LEC-24&25-Distributed-Training/distributed-computation-scaling-model-pre-training.pdf#page=105
[p110]: ../lectures/LEC-24&25-Distributed-Training/distributed-computation-scaling-model-pre-training.pdf#page=110
[p112]: ../lectures/LEC-24&25-Distributed-Training/distributed-computation-scaling-model-pre-training.pdf#page=112
[p113]: ../lectures/LEC-24&25-Distributed-Training/distributed-computation-scaling-model-pre-training.pdf#page=113
[p114]: ../lectures/LEC-24&25-Distributed-Training/distributed-computation-scaling-model-pre-training.pdf#page=114
[p115]: ../lectures/LEC-24&25-Distributed-Training/distributed-computation-scaling-model-pre-training.pdf#page=115
[p116]: ../lectures/LEC-24&25-Distributed-Training/distributed-computation-scaling-model-pre-training.pdf#page=116
[p117]: ../lectures/LEC-24&25-Distributed-Training/distributed-computation-scaling-model-pre-training.pdf#page=117
[p125]: ../lectures/LEC-24&25-Distributed-Training/distributed-computation-scaling-model-pre-training.pdf#page=125
[p126]: ../lectures/LEC-24&25-Distributed-Training/distributed-computation-scaling-model-pre-training.pdf#page=126
[p127]: ../lectures/LEC-24&25-Distributed-Training/distributed-computation-scaling-model-pre-training.pdf#page=127
[p129]: ../lectures/LEC-24&25-Distributed-Training/distributed-computation-scaling-model-pre-training.pdf#page=129
[p140]: ../lectures/LEC-24&25-Distributed-Training/distributed-computation-scaling-model-pre-training.pdf#page=140
[p147]: ../lectures/LEC-24&25-Distributed-Training/distributed-computation-scaling-model-pre-training.pdf#page=147
[p148]: ../lectures/LEC-24&25-Distributed-Training/distributed-computation-scaling-model-pre-training.pdf#page=148
[p156]: ../lectures/LEC-24&25-Distributed-Training/distributed-computation-scaling-model-pre-training.pdf#page=156
[p157]: ../lectures/LEC-24&25-Distributed-Training/distributed-computation-scaling-model-pre-training.pdf#page=157
[p158]: ../lectures/LEC-24&25-Distributed-Training/distributed-computation-scaling-model-pre-training.pdf#page=158
[p167]: ../lectures/LEC-24&25-Distributed-Training/distributed-computation-scaling-model-pre-training.pdf#page=167
