# LEC 19：分布式计算（Distributed Computing）

> SE3331 / CSE-fa26 · Xingda Wei · [课程讲义《Introduction to Parallel Computation》](../lectures/LEC-19-distributed-computing/introduction-to-parallel-computation.pdf)
>
> 页码按 PDF 阅读器计数，共 107 页。第 1 页是目录，同一张幻灯片的动画展开占多页。

**一次训练迭代需要多少计算？一块芯片每秒能完成多少？** 第一个问题可以从矩阵乘法数出来。第二个问题除了看芯片有多少运算单元，还要看程序能否同时用上它们、内存能否及时供数。本讲沿着这两个问题，从单核一直讲到 TPU 集群。

## 1. 从一个线性层估算一步训练的 FLOP

监督学习用样本 $(x_i,y_i)$ 训练模型 $f_W$。以平方误差为例，一条样本的损失是 $\ell_i(W)=\lVert f_W(x_i)-y_i\rVert^2$。小批量随机梯度下降（mini-batch SGD）每步取 $B$ 条样本，沿平均梯度的反方向更新权重，$\eta$ 是学习率。[PDF 第 4–12 页](../lectures/LEC-19-distributed-computing/introduction-to-parallel-computation.pdf#page=4)

$$
W \leftarrow W-\frac{\eta}{B}\sum_{i=1}^{B}\nabla_W\ell_i(W)
$$

看其中一个线性层 $Y=WX$。$W$ 有 $m$ 行、$k$ 列，每一行对应一个输出特征。$X$ 的每一列是一条输入，整批有 $B$ 列。一次浮点乘法或加法各计为一个 **FLOP**，一次乘加计两个。**FLOP/s** 衡量每秒能做多少这样的运算。

| 步骤 | 矩阵计算 | 结果形状 | 计算量从何而来 |
| --- | --- | --- | --- |
| 前向，求本层输出 | $Y=WX$ | $m\times B$ | 每个元素做 $k$ 次乘法和 $k-1$ 次加法，共 $mB(2k-1)$ FLOP |
| 反向，求权重梯度 | $dW=dY\,X^\top$ | $m\times k$ | 每个权重汇总 $B$ 条输入的贡献，约 $2mkB$ FLOP |
| 反向，向前一层传梯度 | $dX=W^\top dY$ | $k\times B$ | 每个输入特征汇总 $m$ 个输出的贡献，约 $2mkB$ FLOP |

这里 $dY=\partial L/\partial Y$ 是损失对本层输出的梯度，$dX$ 又是前一层收到的输出梯度。**反向约为前向的两倍**，因为训练既要知道这层的权重怎么改，也要知道损失如何随这层的输入变化。把各层参与计算的权重数 $mk$ 加起来，记作 $P$，一次训练迭代约需 **$6PB$ FLOP**。这个估算只计主要矩阵乘法，激活函数、注意力分数计算、优化器更新等需要另计。[PDF 第 12–15 页](../lectures/LEC-19-distributed-computing/introduction-to-parallel-computation.pdf#page=12)

### 单卡算一批 token 要多久？

在线性层中，每个 token 都贡献一列输入。对一批序列应用上式时，$B$ 取该批实际参与计算的 **token 总数**。课件用混合专家模型（MoE）举例。模型共有 $2.8\times10^{12}$ 个参数，每个 token 只激活其中 $1.04\times10^{11}$ 个，因此每个 token 的训练计算量约为 $6\times1.04\times10^{11}=6.24\times10^{11}$ FLOP。[PDF 第 16 页](../lectures/LEC-19-distributed-computing/introduction-to-parallel-computation.pdf#page=16)

| 按课件假设估算 | 算式 | 结果 |
| --- | --- | --- |
| 一个 token 的理想计算时间 | $6.24\times10^{11}/(67\times10^{12})$ | 约 9.3 ms |
| 一批 1600 万个 token 的计算量 | $6.24\times10^{11}\times16\times10^6$ | 约 $10^{19}$ FLOP |
| 一张 H100 以 67 TFLOP/s 持续计算这批数据 | $10^{19}/(67\times10^{12})$ | 约 $1.49\times10^5$ 秒，即 41 小时 |

这个数量级估算组合了 **Kimi K3 的每 token 激活参数量、Llama 3 的批大小和 H100 的 FP32 峰值**。41 小时是假设模型与数据可供单卡访问、始终跑满该峰值时的计算时间。比较设备时也要对齐精度和运算类型，课件后面列出的 H100 约 990 TFLOP/s 使用的是稠密 BF16 矩阵运算口径。[PDF 第 16 页](../lectures/LEC-19-distributed-computing/introduction-to-parallel-computation.pdf#page=16) · [PDF 第 23 页](../lectures/LEC-19-distributed-computing/introduction-to-parallel-computation.pdf#page=23)

## 2. 单核与多核怎样得到并行性？

**只知道主频，还算不出 FLOP/s。** 假设程序反复执行独立的浮点加法，每条指令包含取指（Fetch）和执行（ALU）两个阶段，每个阶段各用一拍。三种执行方式给出不同的稳态吞吐。[PDF 第 24–35 页](../lectures/LEC-19-distributed-computing/introduction-to-parallel-computation.pdf#page=24)

| 方式 | 同一拍内做什么 | 课件算例 |
| --- | --- | --- |
| 顺序执行 | 完成第一条的两个阶段后才取下一条 | 10 MHz，每两拍一次加法，得 5 MFLOP/s |
| 流水线（pipeline） | 执行第一条的同时取第二条 | 10 MHz，填满后每拍完成一次，得 10 MFLOP/s。单条仍经过两个阶段 |
| 超标量（superscalar） | 硬件识别相互独立的指令，同一拍发射多条 | 3 GHz、每拍 4 条、每条 1 FLOP，理想值为 12 GFLOP/s |

超标量利用**指令级并行**（ILP）。例如更新四个互不相关的数组元素可同时进行，随后计算 `b = a[0] + a[1]` 就要等两个新值就绪。提高主频受功耗和散热约束，加宽发射又受数据依赖和调度硬件复杂度约束。约 2004 年前后，处理器设计开始把更多新增晶体管用来增加核心，程序也要暴露可并行的工作。[PDF 第 32–38 页](../lectures/LEC-19-distributed-computing/introduction-to-parallel-computation.pdf#page=32)

### 用多个线程求数组和

将 $N$ 个元素分给 $T$ 个线程。线程 $t$ 负责半开区间 $[\lfloor tN/T\rfloor,\lfloor(t+1)N/T\rfloor)$，即使 $N$ 不能整除 $T$，也能覆盖每个元素一次。每个线程先在自己的局部变量中累加，主线程等各线程结束（join）后，再把 $T$ 个部分和相加。这一步叫**归约**（reduction）。循环主体只读共享输入，把对同一个总和的更新留到了最后。[PDF 第 39–40 页](../lectures/LEC-19-distributed-computing/introduction-to-parallel-computation.pdf#page=39)

### 多核共享同一地址，谁来处理缓存副本？

课件让两个核都缓存 `sum = 0`。核 0 把它改成 3，如果核 1 继续命中旧副本就会读出 0。**缓存一致性（cache coherence）**协议以缓存行为单位协调副本。例如写入者先取得写权限，使其他缓存里的旧副本失效，后续读取再取得新数据。[PDF 第 41–49 页](../lectures/LEC-19-distributed-computing/introduction-to-parallel-computation.pdf#page=41)

| 机制 | 怎样找到副本 | 核心数增加时的开销 |
| --- | --- | --- |
| 总线监听（snooping） | 各缓存控制器监听互连上的一致性事务，判断是否持有目标行 | 一次广播需要更多控制器检查，共享互连承受更多流量 |
| 目录协议（directory-based） | 目录记录一行的持有者或共享者，只联系有关核心 | 目录要保存和更新共享状态，争写同一行的请求仍须协调 |

即便缓存副本完全协调，两个线程的 `sum += x` 仍可能都读到同一旧值，然后先后写回，丢掉一次更新。共享累加需要锁或原子读改写，前面的局部求和则避开了这个热点。另一个概念是**内存一致性模型（memory consistency）**，它规定跨地址的读写顺序。课件以 ARM 的较弱内存序为例，线程若要通过标志位发布另一地址的数据，需要相应的同步语义，例如发布写入和获取读取（release/acquire）。[PDF 第 49 页](../lectures/LEC-19-distributed-computing/introduction-to-parallel-computation.pdf#page=49)

## 3. SIMD 一次能加八对数，内存跟得上吗？

多核让各个核推进各自的指令流。**SIMD（Single Instruction, Multiple Data）**则让多个运算通道（lane）共享一条指令，每个通道处理不同元素，从而摊薄取指和译码的成本。以 AVX 的 256 位寄存器为例，它能装下 8 个 32 位浮点数。计算 `C[i] = A[i] + B[i]` 时，一组操作从 A、B 各加载 8 个数，用一条向量加法算出 8 个结果，再一起写回 C。[PDF 第 50–55 页](../lectures/LEC-19-distributed-computing/introduction-to-parallel-computation.pdf#page=50)

**先算每拍要搬多少字节。** 假设数组从 DRAM 流入、结果写回 DRAM，只计两读一写，一组 8 次加法需搬 $(8+8+8)\times4=96$ B。若 2.2 GHz 的核心要每拍完成一组，就需要 $2.2\times10^9\times96\approx211$ GB/s。课件机器的内存带宽是 76.8 GB/s，即使全给这个循环，最多也只能供给 $76.8/12=6.4$ GFLOP/s，低于核心的计算峰值 17.6 GFLOP/s。缓存命中和写分配会改变实际 DRAM 流量。[PDF 第 62 页](../lectures/LEC-19-distributed-computing/introduction-to-parallel-computation.pdf#page=62)

**延迟与带宽各解释哪段时间？** 传输 $D$ 字节的简单模型是 $T\approx L+D/\beta$，其中 $L$ 是启动延迟，$\beta$ 是持续带宽。相互依赖的小请求常在等 $L$，可预知的独立读取则能用预取（prefetch）与计算重叠。持续读大数组时，每秒能送到核心的字节数仍受 $\beta$ 限制。课件里的 AWS Snowmobile 卡车一次运 100 PB，恰好说明一次交付可以延迟很长，同时具有很高的平均搬运带宽。[PDF 第 56–61 页](../lectures/LEC-19-distributed-computing/introduction-to-parallel-computation.pdf#page=56)

### 用 Roofline 找到性能上界

设一段计算做 $F$ 次浮点运算，在 DRAM 与芯片之间实际搬运 $Q$ 字节。**运算强度** $I=F/Q$ 的单位是 FLOP/B。横轴是运算强度，纵轴是吞吐。硬件给出两条上界，一条来自计算单元，一条来自内存带宽。[PDF 第 63–66 页](../lectures/LEC-19-distributed-computing/introduction-to-parallel-computation.pdf#page=63)

$$
P_{\mathrm{attained}}\leq\min(P_{\mathrm{peak}},\,\beta I),
\qquad I_{\mathrm{ridge}}=\frac{P_{\mathrm{peak}}}{\beta}.
$$

- **拐点左侧受带宽限制。** 每字节只做少量运算。上面的向量加法 $I=8/96=1/12$ FLOP/B，因此加宽 ALU 后，内存仍只能供给 6.4 GFLOP/s。对有数据复用的算法，可用分块把数据留在片上，让同样的 DRAM 流量支持更多计算。
- **拐点右侧受算力上界限制。** 此时可通过改善向量化、提高运算通道利用率等方式接近水平线。实际点也可能落在两条上界下方，例如程序有依赖、访存不规则或线程分歧。
- **读课件图。** 水平线为 64 GFLOP/s，拐点在 4 FLOP/B，可反推出带宽为 16 GB/s。图中虚线标出的程序有 2 FLOP/B，对应上界 $16\times2=32$ GFLOP/s。它和上面的 Xeon 向量加法是两个独立算例。

## 4. GPU 如何让程序员写分支，让硬件成组执行？

CPU 将较多芯片面积用于缓存、分支预测和乱序执行，以降低单个线程遇到依赖时的等待。GPU 将更多面积用于运算通道，同时保留许多可调度的线程组。当一组等数据时，可以调度另一组。**SIMT（Single Instruction, Multiple Threads）**允许程序员为一个逻辑线程写普通标量代码，硬件再把多个线程编组执行。NVIDIA 把这样的执行组称为 warp。课件也举了 ispc 的例子，用类似的逐元素写法可以生成 CPU SIMD 指令。[PDF 第 67–78 页](../lectures/LEC-19-distributed-computing/introduction-to-parallel-computation.pdf#page=67)

以图中的 8 个通道为例，线程各读一个 `x`，根据 `x > 0` 选择计算，再写回自己的数组元素。第 1、2、4 个通道读到正数，在 `if` 路径上工作，其余 5 个通道被**掩码（mask）**暂时屏蔽。轮到 `else` 时启用这 5 个通道。两条路径汇合后，8 个通道都能写回。这样的**分支分歧（branch divergence）**让同一组为两条路径分别花时间。若组内线程选择同一路径，就没有这项由分歧造成的开销。[PDF 第 72–78 页](../lectures/LEC-19-distributed-computing/introduction-to-parallel-computation.pdf#page=72)

## 5. 专用矩阵单元怎样减少数据搬运？

训练中反复出现矩阵乘法，CPU 的 AMX、GPU 的 Tensor Core、TPU 的矩阵单元都利用了这种规律。课件用**脉动阵列（systolic array）**说明邻近运算单元如何复用数据。每个处理单元（PE）执行一次乘加 $s\leftarrow s+a\times b$，再把操作数或部分和传给邻居。一个数据块进阵列后可以参与多次乘加，减少回到大容量存储器取数的次数。[PDF 第 79–82 页](../lectures/LEC-19-distributed-computing/introduction-to-parallel-computation.pdf#page=79)

对于 $C=AB$，每个结果都是 $c_{ij}=\sum_k a_{ik}b_{kj}$。以 $c_{11}=a_{11}b_{11}+a_{12}b_{21}$ 为例，两种数据流都得出同一个数，但两项乘积的相遇地点不同。[PDF 第 82–96 页](../lectures/LEC-19-distributed-computing/introduction-to-parallel-computation.pdf#page=82)

| 数据流 | 哪个量留在 PE 中？ | $c_{11}$ 如何产生？ |
| --- | --- | --- |
| 输出驻留（output stationary，OS） | 输出的部分和 | A 向右移动，B 向下移动，边界错开送入，使匹配的数在同一拍相遇。两对输入先后经过负责 $c_{11}$ 的同一个 PE，累加完成后随输出块逐行移出 |
| 权重驻留（weight stationary，WS） | 预先装入的权重 B | 第一列的两个 PE 分别保存 $b_{11}$ 和 $b_{21}$。上方 PE 产生 $a_{11}b_{11}$，部分和向下传，下方 PE 加上 $a_{12}b_{21}$，结果从底边输出。后续输入行可沿用同一份 B |

### 同样 4 个 PE，为什么一种数据流有时快一倍？

课件用一个 $2\times2$ 阵列，每个 PE 每拍最多做一次乘加（MAC）。**利用率 = 有效 MAC 数 ÷（4 个 PE × 总拍数）**。分子只数真正贡献于结果的乘加，分母也包含装权重、填充阵列和排出结果时占用的时间。[PDF 第 98–100 页](../lectures/LEC-19-distributed-computing/introduction-to-parallel-computation.pdf#page=98)

| 矩阵形状 | OS 利用率 | WS 利用率 | 原因 |
| --- | --- | --- | --- |
| $(2\times2)(2\times2)$ | $8/24\approx33\%$ | $8/24\approx33\%$ | 只有 8 次有效 MAC，两种安排都用 6 拍 |
| $(2\times8)(8\times2)$，内积长 | $32/48\approx67\%$ | $32/96\approx33\%$ | OS 让 4 个输出留在原位，各累加 8 项。WS 要分 4 批换入权重 |
| $(8\times2)(2\times2)$，输入行多 | $32/96\approx33\%$ | $32/48\approx67\%$ | WS 装一次权重即可连续处理 8 行。OS 要分 4 块计算和移出输出 |

后两例都要做 32 次 MAC。选对驻留对象，总时间就能从 24 拍降到 12 拍。这里的具体比例取决于课件给定的阵列和调度方式。判断新形状时，先找出哪个块装得进阵列，再数留下它以后能连续复用多少次。

## 6. 为什么最后走向分布式计算？

流水线和超标量利用一条指令流中的独立工作，SIMD 和 SIMT 利用不同数据上的相同操作，多核允许独立指令流并行，专用阵列则用固定的数据流高效执行矩阵乘法。四条路可以叠加在同一块芯片上，同时也各有代价。专用单元能支持的运算更少，ASIC 的设计、验证和流片成本高。继续升频要解决散热，继续增加核心要有足够的芯片面积、内存带宽和互连能力。[PDF 第 79–81 页](../lectures/LEC-19-distributed-computing/introduction-to-parallel-computation.pdf#page=79) · [PDF 第 101–106 页](../lectures/LEC-19-distributed-computing/introduction-to-parallel-computation.pdf#page=101)

课件最后给出 Google TPU v4 集群的例子。用开头的训练数值外推，假设工作能均分给 64 块同等设备，每块都达到算例中的峰值，忽略通信与等待，理想时间约为 $41.4/64$ 小时，即 39 分钟。[PDF 第 104–106 页](../lectures/LEC-19-distributed-computing/introduction-to-parallel-computation.pdf#page=104)

**把 SGD 放到两台机器上，会多出哪一步？** 作为延伸，假设两台机器都能容纳同一份权重，各自处理半批样本，算出本地平均梯度 $g_1$ 和 $g_2$。要完成与整批相同的更新，两台机器都需要得到 $(g_1+g_2)/2$。前向和反向可在本地同时做，合并梯度却要跨机传数据。这个归约与前面合并线程部分和的思路相同，多出来的网络传输要消耗带宽，下一次依赖新权重的计算也要等合并完成。上一讲的 RDMA 就关系到这些字节如何在设备间搬运。[LEC 18 的 RDMA 笔记](LEC-18-RDMA.md)

## 复习自测

1. **把同样多的 token 装成更少、更长的序列，$6PB$ 这一项怎样变化？** 若每个 token 仍激活同样多的参数，线性层的估算基本不变。序列变长会改变注意力等其他部分的成本。
2. **一个程序的强度是 0.5 FLOP/B，内存带宽为 80 GB/s，峰值算力为 200 GFLOP/s。算力翻倍有多大帮助？** 带宽给出的上界是 40 GFLOP/s，单独把计算峰值提高到 400 GFLOP/s，上界仍是 40 GFLOP/s。
3. **两个线程各自读到 `sum = 10`，分别加 1 和 2，再写回。即使缓存一致，为什么结果也可能是 12？** 两个线程都用 10 计算，后写的 12 可以覆盖先写的 11。局部求和后归约，或对共享变量执行原子加法，都能保留两次贡献。
4. **同一组线程里只有一个线程走很长的分支，会发生什么？** 执行该路径时，组内可能只有一个通道做有效工作。即使整个程序中这种输入很少，它们分布在哪些组也会影响效率。
5. **同一个 $2\times2$ 权重块被许多输入行重复使用，哪种数据流更适合课件的小阵列？** WS 可以让权重驻留，让不同输入行连续流过。若输出块固定而内积维度很长，则 OS 能让部分和留在原位持续累加。
