# LEC 20：GPU 与 FlashAttention（GPUs and FlashAttention）

> SE3331 / CSE-fa26 · Xingda Wei · [课程讲义《(GP)GPU, Tiling and FlashAttention》](../lectures/LEC-20-GPUs&FlashAttention/gp-gpu-tiling-and-flashattention.pdf)
>
> 文中页码按 PDF 阅读器计数。全文件共 96 页，第 1 页是目录，动画的每一步各占一页。

**算一次注意力，需要把每对 token 的分数都写进显存吗？** 后一个算子需要的是用这些分数加权后的输出。只要能在片上把一小块分数用完，就可以省去整张分数矩阵的写回和重读。要看清 FlashAttention 怎样做到这一点，先从 GPU 如何执行一次矩阵乘法说起。

## 1. 从给像素着色到用 GPU 做矩阵乘法

一帧 $1920\times1080$ 的图像约有 207 万个像素。每秒画 60 帧，就要每秒处理约 1.24 亿个像素。交给单个 3 GHz CPU 核，每个像素平均只有约 24 个时钟周期，还要采样纹理、计算光照。GPU 利用的是这些片元（fragment）之间的大量并行性。同一段着色程序可以处理许多片元，每个片元有自己的坐标和输入。[PDF 第 6–14 页][graphics]

早期 GPU 把渲染步骤固化到硬件里。但金属和玻璃对同一束光的响应不同，开发者需要能改写着色规则。**可编程着色器（shader）**让顶点着色器计算顶点位置，让片元着色器读取纹理、计算颜色，再由渲染流水线写入帧缓冲。把两张输入纹理换成矩阵 $A,B$，让位置 $(i,j)$ 的片元返回 $\sum_k A_{ik}B_{kj}$，输出图像就成了矩阵 $C=AB$。这就是用图形硬件做通用计算（GPGPU）的一个早期例子。CUDA 进一步让程序员直接用数组、线程索引和计算内核（kernel）表达同一件事。[PDF 第 9–17 页][shader]

## 2. CUDA 如何安排线程，数据放在哪里？

在 **SIMT（Single Instruction, Multiple Threads）**模型下，程序员写一个线程的标量程序。例如向量加法中，线程用 `i = blockIdx.x * blockDim.x + threadIdx.x` 找到元素，在 $i<n$ 时计算 $C_i=A_i+B_i$。同一份程序会由许多线程执行。[PDF 第 17–20 页][cuda]

| 层级 | 在一次 kernel 启动中负责什么 |
| --- | --- |
| 线程（thread） | 有自己的索引和寄存器状态，可以计算一个元素或一小组元素。 |
| 线程束（warp） | NVIDIA GPU 把同一个线程块里的线程按 32 个一组调度。一条指令由组内当前活跃的线程共同执行。 |
| 线程块（thread block / CTA） | 一个块在一个流式多处理器（SM）上执行。块内线程可以通过共享内存交换数据，用块级屏障同步。 |
| 网格（grid） | 一次启动产生一个由许多线程块组成的网格。普通线程块可按任意顺序调度，许多块可以在不同 SM 上同时工作。 |

**延迟隐藏与分支分歧。** 一个 warp 等显存数据时，SM 的调度器可以发射另一个就绪 warp 的指令。若同一 warp 有一半线程走 `if`，另一半走 `else`，发射每条路径的指令时只有对应的线程活跃。两条路径都很长时，许多执行通道会闲置。课件用“共享一个程序计数器”画出这个过程。Volta 起硬件维护每线程的程序计数器，仍会把同一路径上的活跃线程编组发射。[PDF 第 21–26 页][divergence] · [NVIDIA CUDA 编程指南](https://docs.nvidia.com/cuda/cuda-programming-guide/03-advanced/advanced-kernel-programming.html#simt-execution-model)

**怎样把数组中每段连续的 128 个元素倒序写入输出数组？** 一个块用 128 个线程，各自从全局显存读一个元素到共享内存 `buf[t]`。所有线程执行 `__syncthreads()` 后，线程 $t$ 把 `buf[127-t]` 读入自己的寄存器，再写到输出数组中自己负责的位置。屏障保证了线程 0 去读槽位 127 时，线程 127 已经写好它。共享内存由程序显式管理，块内线程看到同一个缓冲区。[PDF 第 20 页][reverse]

**算力也分工。** V100 的一个 SM 同时有标量 FP32 单元（CUDA Core）和专做矩阵乘加的 Tensor Core。一个第一代 Tensor Core 每拍可完成 $4\times4\times4=64$ 次标量乘加。程序使用 WMMA 接口时，整个 warp 协作装入矩阵片段、执行矩阵乘加、写回结果。课件的 $16\times16\times16$ 是这次 warp 级运算的形状。[PDF 第 27–29 页][tensor]

比较 GPU 时，要先看程序会用到哪类执行单元。以同代 RTX 4090 和 H100 SXM 为例，按课件口径，两者的标量 FP32 峰值分别约为 83 和 67 TFLOP/s，稠密 Tensor FP16 峰值则约为 165 和 989 TFLOP/s。同一对芯片，换一种运算，峰值排序就会倒过来。[PDF 第 33 页][ada]

为什么矩阵乘法还要关心供数？按课件的峰值口径，从 V100 到 B200，稠密 FP16 Tensor 算力约增至 18 倍，显存带宽约增至 9 倍。再看 A100 **40 GB 版本**的层次图，片上 SRAM 的合计带宽约 19 TB/s，HBM（高带宽显存）约 1.5 TB/s，但片上 SRAM 合计只有约 20 MB，且分布在各 SM 上。要让 Tensor Core 持续工作，就得使每次从 HBM 搬进来的数据参与多次乘加。这也对应上一讲 Roofline 模型中的**运算强度**，即每搬运一字节能做多少次浮点运算。[PDF 第 30–36 页][hardware] · [LEC 19 笔记](LEC-19-distributed-computing.md)

## 3. 矩阵乘法的三种访存方式

设 $A$ 为 $N\times K$，$B$ 为 $K\times M$，结果 $C$ 为 $N\times M$。各方案都做 $NMK$ 次乘加。下面按课件的简化模型计数，矩阵按行连续存放，一条缓存行容纳 $L$ 个元素，输入来自 HBM，输出从零开始累加后写回。**搬运量的单位是元素**，乘以每个元素所占字节数才得到字节数。[PDF 第 37–41 页][matmul]

| 方案 | 最内层循环实际访问什么 | 对 HBM 搬运量的影响 |
| --- | --- | --- |
| 逐元素点积，顺序 $i,j,k$ | 固定 $C_{ij}$，顺着 $A$ 的一行、跨着 $B$ 的多行读取。 | 若每次跨行读取 $B_{kj}$ 都未命中，且一行只用上一个元素，这部分就搬约 $NMKL$ 个元素。 |
| 交换循环，顺序 $i,k,j$ | 固定 $A_{ik}$，连续扫描 $B$ 和 $C$ 的一行。 | 读入一条缓存行后能用完其中的 $L$ 个元素，模型中的主项降至 $O(NMK)$ 个元素。 |
| 分块（tiling） | 保留一块 $C$ 的部分和，沿 $K$ 依次载入配对的 $A,B$ 子块。 | 一块 $A$ 同时服务多列输出，一块 $B$ 同时服务多行输出，$C$ 完成后才写回。 |

前两行描述课件给定的缓存命中与跨行失配情形。真实 GPU 的 HBM 流量还取决于一个 warp 中多个线程的访存能否合并，以及数据是否命中缓存。改变存储布局也有局限。例如线性层前向 $Y=XW$ 的点积要读 $W$ 的一列，反向 $dX=dY\,W^\top$ 的点积要读原来 $W$ 的一行。把 $W$ 改为列优先，会把跨行访问的代价转到另一个方向。[PDF 第 42–46 页][reorder]

### 分块究竟省了多少次读取？

让一个线程块负责 $B_N\times B_M$ 个输出。每轮读入形状为 $B_N\times B_K$ 和 $B_K\times B_M$ 的两个输入块，在片上更新同一块 $C$。每个 $A$ 元素用于 $B_M$ 列，每个 $B$ 元素用于 $B_N$ 行。假设维度能整除、各块装得进片上存储，并忽略不同线程块之间的缓存复用，整次乘法的 HBM 元素数为

$$
\underbrace{\frac{NMK}{B_M}}_{\text{读 }A}
+\underbrace{\frac{NMK}{B_N}}_{\text{读 }B}
+\underbrace{NM}_{\text{写 }C}.
$$

例如，每个 $A$ 块本身有 $B_N B_K$ 个元素，一共加载 $(N/B_N)(M/B_M)(K/B_K)$ 次，两者相乘就得到第一项。若 $B_N=B_M=32$，理想情况下读入的每个输入元素可用于 32 次乘加。只增大 $B_K$ 会同时增大单次载入量、减少载入轮数，因此它在这个公式中约掉了。它仍会影响占用的共享内存、流水线和 Tensor Core 指令的选择。实际实现还要让多个线程块能同时驻留，常通过试跑候选块大小来选配置。[PDF 第 47–51 页][tiling]

## 4. 普通注意力把哪些中间结果写进显存？

以单个注意力头的前向计算为例，$N$ 是序列长度，$d$ 是头维度。将输入分别投影为 $Q=XW_Q$、$K=XW_K$、$V=XW_V$，三者的形状均为 $N\times d$。查询 $q_i$ 与键 $k_j$ 的点积决定位置 $i$ 应该给位置 $j$ 的值 $v_j$ 多大权重。标准缩放点积注意力写为

$$
S=\frac{QK^\top}{\sqrt d}+\mathrm{mask},\qquad
P=\mathrm{softmax}_{\mathrm{row}}(S),\qquad O=PV.
$$

因果注意力中，$j\le i$ 时掩码为 0，$j>i$ 时为 $-\infty$，所以未来位置的权重为 0。对课件的 “She is a hero.”，位置 “is” 的归一化分母只包含 “She” 和 “is” 两项。课件示例代码省略了 $1/\sqrt d$，标准公式中的缩放可在算出分数块时一起完成。[PDF 第 52–56 页][attention] · [Transformer 原论文 §3.2.1](https://arxiv.org/html/1706.03762v7#S3.SS2.SSS1)

| 已得到 $Q,K,V$ 后的步骤 | 分开执行时的 HBM 数据流 |
| --- | --- |
| $QK^\top$，缩放并加掩码 | 读入 $Q,K$，写出 $N\times N$ 分数矩阵 $S$。 |
| 逐行 softmax | 读 $S$，沿每行归一化，写出 $N\times N$ 权重矩阵 $P$。 |
| $PV$ | 读 $P,V$，写出 $N\times d$ 的结果 $O$。 |

即使两次矩阵乘法都做了分块，三个算子之间仍要传递 $S,P$。例如 $N=4096$ 时，若每个元素用 2 B，每张完整矩阵都占 **32 MiB**。仅两张中间矩阵各写一次、读一次，就要传 **128 MiB**。这是单头、显式存放完整方阵的算例，尚未计入 $Q,K,V,O$ 的流量。[PDF 第 57–64 页][separate]

## 5. FlashAttention 如何边看分数边算输出？

先暂时拿掉 softmax。固定一块查询 $Q_i$，把键和值按相同的 token 边界切成 $K_j,V_j$，则输出块为 $\sum_j (Q_iK_j^\top)V_j$。算出一小块分数就立刻乘以对应的 $V_j$，累加到片上输出块，然后复用这块临时空间。加回 softmax 后，困难在于每个权重的分母取决于这一行的**所有可见键**。分别在各块内做 softmax 再把结果相加，会让每块的权重和都等于 1。[PDF 第 64–75 页][fusion]

### 把除法推迟到最后

对一个查询，记分数为 $s_j$，它要的结果是 $o=\sum_j e^{s_j}v_j/\sum_j e^{s_j}$。只要留着加权分子和分母，就能最后只除一次。直接求指数会溢出，例如课件中的 $e^{100}$、$e^{101}$ 在 FP32 中都超出范围。整行同时减去最大值，分子分母会乘上相同因子，商保持相等。分块时最大值也会变化，因此对**已经处理的键集合** $J$，每一行维护下面三个量。[PDF 第 76–92 页][online]

$$
m=\max_{j\in J}s_j,\qquad
\ell=\sum_{j\in J}e^{s_j-m},\qquad
u=\sum_{j\in J}e^{s_j-m}v_j.
$$

其中 $m,\ell$ 是标量，$u$ 是 $d$ 维向量。新块的可见位置集合为 $T$，令 $m'=\max(m,\max_{j\in T}s_j)$，$\alpha=e^{m-m'}$。旧项在新基准下的权重满足 $e^{s_j-m'}=\alpha e^{s_j-m}$，所以**分子和分母都要乘同一个 $\alpha$**，再加上新项。

$$
\ell'=\alpha\ell+\sum_{j\in T}e^{s_j-m'},\qquad
u'=\alpha u+\sum_{j\in T}e^{s_j-m'}v_j,\qquad
o_{\mathrm{final}}=u_{\mathrm{final}}/\ell_{\mathrm{final}}.
$$

**手算一次最大值变大的情形。** 把分数 $[100,101]$ 分成两个块，取标量值 $[2,8]$。第一块结束时 $(m,\ell,u)=(100,1,2)$。读到 101 后，旧贡献乘 $e^{-1}$，新贡献权重为 1。最后 $o=(2e^{-1}+8)/(e^{-1}+1)\approx6.386$，与整行同时减去 101 后直接算 softmax 一致。第二个值分数更高，因此得到的结果也更靠近 8。[PDF 第 86–93 页][stable]

### 一个融合 kernel 的前向流程

下面按课件固定查询块、依次扫描键值块。每个查询行从 $m=-\infty,\ell=0,u=\mathbf 0$ 开始。伪代码中的逐行更新可并行执行，整块的加权求和可写成矩阵乘法。[PDF 第 93 页][kernel]

```text
并行处理每个查询块 Qi
    从 HBM 读入 Qi，在片上初始化各行的 m、ℓ、u
    按 token 顺序遍历与 Qi 有可见位置的键值块 Kj、Vj
        读入 Kj、Vj，计算分数块 Qi @ Kjᵀ / √d
        对 Qi 中的每一行
            取本块中该行可见的分数 s 和对应的值 V；若为空，跳过本行更新
            m_new = max(m, max(s))
            α = exp(m - m_new)
            p = exp(s - m_new)
            ℓ = α * ℓ + sum(p)
            u = α * u + p @ V
            m = m_new
    将每行的 u / ℓ 写回 HBM，作为输出块 Oi
```

跳过整块未来位置能省去点积，跨过因果对角线的块还需按行掩码。每处理完一个键值块就可以丢弃它的分数块。最终输出仍是同一数学定义下的精确注意力，浮点求和次序改变时可能有舍入差异。[PDF 第 61 页][mask] · [PDF 第 87–95 页][state]

## 6. 分开数计算量、显存占用和 HBM 流量

沿用课件的查询块外循环。设每块有 $B_Q$ 行查询，$M_s$ 为可用片上存储所能容纳的元素数。为便于计数，先看无掩码、块大小整除序列长度的情形。[PDF 第 69–71 页][traffic]

- **计算量。** 每个查询仍要和 $N$ 个键做长度为 $d$ 的点积，再对值加权。两次矩阵乘法共约 $4N^2d$ FLOP（一次乘加计两次），前向计算量为 $\Theta(N^2d)$。因果掩码允许跳过上三角，数量级相同。
- **显存占用。** 分开执行会在 HBM 中生成 $N\times N$ 的中间矩阵。融合后，分数与权重只在片上短暂保留一块，HBM 中的 $Q,K,V,O$ 各有 $Nd$ 个元素。训练时还可保存每行的归一化统计量，用于反向重算。
- **HBM 流量。** $Q$ 读一次、$O$ 写一次，共 $2Nd$ 个元素。每个查询块都要读完整的 $K,V$，共约 $2(N/B_Q)Nd$ 个元素。让 $Q$ 块占片上容量的固定比例，且给输出、键值和分数块留足空间，则 $B_Qd=\Theta(M_s)$。代入得 $O(Nd+N^2d^2/M_s)$。在论文讨论的 $d\le M_s\le Nd$ 范围内，可写成 $O(N^2d^2/M_s)$。固定 $d,M_s$ 时，序列变长仍会带来二次增长，因为不同查询块会重读键和值。[FlashAttention 原论文 §3.2][paper]

课件最后提到，FlashAttention-2 改进线程块和 warp 之间的分工，FlashAttention-3 在 Hopper 上利用异步执行和低精度计算，FlashAttention-4 则针对 Blackwell 重新安排流水线。三代优化都要回答同一个问题。矩阵单元更快以后，下一段等待会出现在数据搬运、线程间同步，还是 softmax 的指数运算上？[PDF 第 94–95 页][later]

## 复习自测

1. **当一个 warp 在等 HBM 时，多启动一些线程能解决什么？** 有其他就绪 warp 时，调度器可以切换发射来隐藏延迟。若 HBM 带宽已经用满，增加线程无法提高每秒送达的字节数，此时要想办法复用已读入的数据。
2. **矩阵乘法把 $B_M$ 翻倍，哪一项 HBM 流量减半？** 在片上装得下的前提下，读 $A$ 的项 $NMK/B_M$ 减半，因为同一块 $A$ 可以服务两倍的输出列。读 $B$ 和写 $C$ 的项保持原值。
3. **两块各只有一个键，分别做 softmax 后再平均两个输出，会得到什么？** 每块内唯一的权重都是 1，取平均后两个值各占一半。在上面的算例中会得到 5，而整行归一化得到约 6.386。合并时需要保留两块各自的指数和，以及计算该和时使用的最大值。
4. **为什么省掉两张 $N\times N$ 矩阵以后，仍要计算二次数量的分数？** 每个可见的查询与键仍要配对。FlashAttention 让分数产生后就在片上参与加权，省下的是中间结果占用的显存及其往返 HBM 的流量。

[graphics]: ../lectures/LEC-20-GPUs&FlashAttention/gp-gpu-tiling-and-flashattention.pdf#page=6
[shader]: ../lectures/LEC-20-GPUs&FlashAttention/gp-gpu-tiling-and-flashattention.pdf#page=9
[cuda]: ../lectures/LEC-20-GPUs&FlashAttention/gp-gpu-tiling-and-flashattention.pdf#page=17
[divergence]: ../lectures/LEC-20-GPUs&FlashAttention/gp-gpu-tiling-and-flashattention.pdf#page=21
[reverse]: ../lectures/LEC-20-GPUs&FlashAttention/gp-gpu-tiling-and-flashattention.pdf#page=20
[tensor]: ../lectures/LEC-20-GPUs&FlashAttention/gp-gpu-tiling-and-flashattention.pdf#page=27
[ada]: ../lectures/LEC-20-GPUs&FlashAttention/gp-gpu-tiling-and-flashattention.pdf#page=33
[hardware]: ../lectures/LEC-20-GPUs&FlashAttention/gp-gpu-tiling-and-flashattention.pdf#page=30
[matmul]: ../lectures/LEC-20-GPUs&FlashAttention/gp-gpu-tiling-and-flashattention.pdf#page=37
[reorder]: ../lectures/LEC-20-GPUs&FlashAttention/gp-gpu-tiling-and-flashattention.pdf#page=42
[tiling]: ../lectures/LEC-20-GPUs&FlashAttention/gp-gpu-tiling-and-flashattention.pdf#page=47
[attention]: ../lectures/LEC-20-GPUs&FlashAttention/gp-gpu-tiling-and-flashattention.pdf#page=52
[separate]: ../lectures/LEC-20-GPUs&FlashAttention/gp-gpu-tiling-and-flashattention.pdf#page=57
[fusion]: ../lectures/LEC-20-GPUs&FlashAttention/gp-gpu-tiling-and-flashattention.pdf#page=64
[online]: ../lectures/LEC-20-GPUs&FlashAttention/gp-gpu-tiling-and-flashattention.pdf#page=76
[stable]: ../lectures/LEC-20-GPUs&FlashAttention/gp-gpu-tiling-and-flashattention.pdf#page=86
[kernel]: ../lectures/LEC-20-GPUs&FlashAttention/gp-gpu-tiling-and-flashattention.pdf#page=93
[mask]: ../lectures/LEC-20-GPUs&FlashAttention/gp-gpu-tiling-and-flashattention.pdf#page=61
[state]: ../lectures/LEC-20-GPUs&FlashAttention/gp-gpu-tiling-and-flashattention.pdf#page=87
[traffic]: ../lectures/LEC-20-GPUs&FlashAttention/gp-gpu-tiling-and-flashattention.pdf#page=69
[later]: ../lectures/LEC-20-GPUs&FlashAttention/gp-gpu-tiling-and-flashattention.pdf#page=94
[paper]: https://arxiv.org/html/2205.14135v2#S3.SS2
