# LEC 18：RDMA（远程直接内存访问）

> SE3331 / CSE-fa26 · Xingda Wei · [课程讲义《An Introduction to Modern Networking》](../lectures/LEC-18-RDMA/an-introduction-to-modern-networking.pdf)
>
> 下文按 PDF 阅读器显示的页码定位。全文件共 176 页，第 1 页是目录，同一张幻灯片的动画展开占多页。性能数字均按相应课件实例解读。

## 1. 一个 KV 查询的时间花在哪里？

一次网页请求可能先到负载均衡器，再到应用服务器，随后访问缓存或数据库。即使键值对已经在另一台机器的内存里，查询仍要经过两端的软件栈。在课件的例子中，链路与交换约 **1–10 μs**，Linux TCP/IP 路径约 **50–200 μs**，一次 KV 查询的应用处理约 **8–100 μs**。当查询只需读几个字节时，递交消息就可能比查询本身更费时。[PDF 第 3–16 页](../lectures/LEC-18-RDMA/an-introduction-to-modern-networking.pdf#page=3)

从一次普通的 socket 写入看，应用调用 `write()`，内核复制用户数据，执行 socket 和 TCP/IP 处理，驱动将描述符放入发送环，网卡（NIC）再用直接内存访问（DMA）读取数据。提高链路带宽能缩短发送比特所需的时间，但这些逐次提交、复制和协议处理仍会占用 CPU。

| 数据路径 | 每次通信时谁做什么 | 主要取舍 |
| --- | --- | --- |
| Linux socket | 应用进内核，内核协议栈和驱动处理收发 | 应用可直接使用 TCP 的可靠字节流，需承担系统调用和协议栈开销 |
| DPDK | 用户态程序直接访问网卡收发队列，由 CPU 运行应用选用的协议 | 可定制报文和处理逻辑，如 MICA 的 KV 服务。若需要可靠传输，须在用户态实现或复用相应协议栈 |
| RDMA（Remote Direct Memory Access） | 应用向支持 RDMA 的网卡（RNIC）提交操作，网卡处理传输协议，并用 DMA 访问应用缓冲区 | 常用数据路径绕过内核，网卡能直接放置数据。程序要管理队列、缓冲区和完成状态 |

**内核旁路、零拷贝、远端 CPU 旁路各省去哪一步？** 内核旁路省去每次收发进入内核协议栈的工作，建连和内存注册仍需系统支持。零拷贝省去载荷在应用缓冲区与中间缓冲区之间的 CPU 复制，字节仍经 DMA、PCIe 和网络搬运。对于普通单边读写，远端 RNIC 能独立完成内存访问。对于远程过程调用（RPC），接收消息后运行查询逻辑仍需要远端处理器。[PDF 第 17–20、40–42、100 页](../lectures/LEC-18-RDMA/an-introduction-to-modern-networking.pdf#page=17)

### 同一种内存操作可以由哪些网络承载？

| 实现 | 线上承载方式 | 部署含义 |
| --- | --- | --- |
| InfiniBand（IB） | 从链路层到传输层采用 IB 协议 | 需要 IB 网卡和交换网络 |
| RoCE v1 | Ethernet 帧承载 IB 报文 | 在二层以太网域内传输 |
| RoCE v2 | IB 传输报文封装在 UDP/IP 中，再经 Ethernet 发送 | 可由 IP 路由器转发。使用 UDP 封装的 RC 仍由两端 RNIC 实现可靠传输 |
| iWARP | 在 TCP/IP 上实现 RDMA 数据放置和操作 | 复用可路由的 TCP/IP 网络，可靠字节传输由 TCP 提供 |

RoCE v2 和 iWARP 决定报文如何跨网络，SEND 和 WRITE 决定对端收到报文后执行什么操作。[PDF 第 21–24 页](../lectures/LEC-18-RDMA/an-introduction-to-modern-networking.pdf#page=21)

## 2. 从建连到发送一条 Hello

### 队列里装的是什么？

Verbs 是应用提交 RDMA 操作的接口。程序将工作请求（work request，WR）交给 verbs，网卡消费队列中的工作项（work queue element，WQE），把执行结果写入完成队列。**提交成功和执行成功发生在不同时间。**

| 对象 | 应用交给它什么，或从它取回什么？ |
| --- | --- |
| SQ，Send Queue | 待执行的操作描述符。SEND、READ、WRITE 和原子操作都从发起方的 SQ 提交 |
| RQ，Receive Queue | 预先投递的接收工作请求，每项指定可接收消息的本地缓冲区。载荷落入该缓冲区 |
| QP，Queue Pair | 一个发送队列和一个接收队列，代表本地通信端点 |
| CQ，Completion Queue | 含请求标识、状态等信息的完成项（CQE）。发送和接收可关联同一个 CQ，也可分开，多个 QP 也可共享 CQ |

课件图把 SQ、CQ、RQ 并排画，是为了展示应用如何使用它们。创建 QP 时，程序分别为 SQ、RQ 指定关联的 CQ。[PDF 第 25–28 页](../lectures/LEC-18-RDMA/an-introduction-to-modern-networking.pdf#page=25) · [libibverbs 的 QP 接口](https://man7.org/linux/man-pages/man3/ibv_create_qp.3.html)

### RC 如何找到对端？

本讲主要使用 **RC（Reliable Connected）**。每个 RC QP 与一个对端 QP 配对，RNIC 维护该连接的有序传输、确认和重传。**UD（Unreliable Datagram）** 的一个 QP 可以向多个对端发消息，支持双边消息收发，交付与顺序均无保证。本讲最后的 FaSST 案例利用了这一点。

课件中，双方创建 QP 后采用带外建连，借助已有的 TCP/UDP 控制通道交换 QP 编号、网卡地址和其他连接参数，再分别调用 `ibv_modify_qp()` 配置本地端点。两端准备好以后，业务操作才走 RC 的数据路径。若后续还要做单边访问，双方还需约定可访问的内存区域。**知道对端 QP 解决“跟谁通信”，获得内存授权解决“能读写哪一段”。** [PDF 第 43–51 页](../lectures/LEC-18-RDMA/an-introduction-to-modern-networking.pdf#page=43)

### Bob 给 Alice 发五个字节

设 RC 连接已建立，双方使用已注册的缓冲区，Bob 为这次发送请求完成通知。[PDF 第 29–40 页](../lectures/LEC-18-RDMA/an-introduction-to-modern-networking.pdf#page=29)

1. **Alice 先给出落点。** 她调用 `ibv_post_recv()`，把一个至少能容纳 5 B 的缓冲区投递到自己的 RQ。注册内存使网卡有权访问它，投递接收请求则把它交给网卡承接下一条消息。
2. **Bob 提交 SEND。** 他用 `ibv_post_send()` 指定操作码 `IBV_WR_SEND`，描述本地缓冲区中的五个字节 `Hello`。Bob 只需知道发往哪个 QP，接收地址由 Alice 的接收请求决定。
3. **两块网卡传输数据。** Bob 的 RNIC 读取载荷并发送。Alice 的 RNIC 消耗一个接收工作项，将数据 DMA 写入对应缓冲区，记录接收完成，并按 RC 协议确认传输。
4. **双方各查自己的 CQ。** Bob 看到成功的发送完成后，可以复用本例的非内联发送缓冲区。Alice 用 `ibv_poll_cq()` 取到成功的接收完成，按完成项报告的长度读取 `Hello`。两端轮询的先后由各自调度决定。[libibverbs 的发送与缓冲区语义](https://man7.org/linux/man-pages/man3/ibv_post_send.3.html)

Bob 的提交调用返回时，RNIC 可能还没有发出消息。即使 Bob 随后查到发送完成，要得知 Alice 是否已经执行某笔更新，他仍需等应用层确认。双边（two-sided）指双方都要准备工作请求，双方 CPU 的执行时间可以错开。

## 3. 同一次远程复制，为什么单边 WRITE 能省掉远端 CPU？

Bob 要把自己 `src` 起始的 `n` 个字节复制到 Alice 的 `dst`。如果目标地址和权限已经约定，两种方式能产生相同的内存结果，远端做的工作却很不同。[PDF 第 60–84 页](../lectures/LEC-18-RDMA/an-introduction-to-modern-networking.pdf#page=60)

| | 双边 RPC 实现复制 | 普通单边 RDMA WRITE |
| --- | --- | --- |
| Bob 提交什么 | 一条含复制命令、目标位置、长度和数据的消息 | 一个描述本地源、远端目标和权限键的 WRITE |
| 数据先落在哪里 | Alice 为 SEND 预投递的接收缓冲区 | Alice 已授权的最终目标 `dst` |
| 谁完成复制 | Alice 的 CPU 取出消息，执行 `memcpy`，发送应用层回复 | Alice 的 RNIC 校验并直接写入 `dst`，由硬件确认传输 |
| Alice 如何感知操作 | 有接收完成项，应用可取出并处理 | 普通 WRITE 不消耗远端 RQ，也不会自动生成远端接收完成项。需要通知时可另行约定，或采用 WRITE with Immediate |

### 顺着一次 WRITE 看 MMIO、DMA 与 ACK

下图采用课件的 RC、非内联载荷、请求本地完成通知的例子。**MMIO** 是处理器访问映射到地址空间的设备寄存器，“敲门铃”（doorbell）通知网卡有新工作。**DMA** 是设备主动读写内存，在这里用于读取载荷、放置载荷和写回完成项。[PDF 第 77–83、94–99 页](../lectures/LEC-18-RDMA/an-introduction-to-modern-networking.pdf#page=77)

```mermaid
sequenceDiagram
    participant B as Bob 的 CPU
    participant BN as Bob 的 RNIC
    participant BM as Bob 的内存
    participant AN as Alice 的 RNIC
    participant AM as Alice 的内存
    B->>BN: ① 提交 WRITE，写 doorbell
    BN->>BM: ② DMA 读 src 处的载荷
    BM-->>BN: 返回载荷
    BN->>AN: ③ 发送 WRITE，携带目标地址、rkey 和载荷
    AN->>AM: ④ 校验权限与范围后，DMA 写 dst
    AN-->>BN: ⑤ RC 传输层 ACK
    BN->>BM: ⑥ DMA 写本地完成项
```

第 ④ 步的权限来自 **内存注册（memory registration）**。Alice 先用 `ibv_reg_mr()` 注册目标内存区域（MR），指定地址、长度和允许的操作，并把目标地址和远端键交给 Bob。典型的非内联 WRITE 描述符包含两组信息。[PDF 第 85–93 页](../lectures/LEC-18-RDMA/an-introduction-to-modern-networking.pdf#page=85)

| 描述符字段 | 由谁提供 | 哪一端使用 |
| --- | --- | --- |
| 本地 `src, n, lkey` | Bob 使用自己源 MR 的本地键 | Bob 的 RNIC 定位并读取源缓冲区 |
| 远端 `dst, rkey` | Alice 把目标 MR 的远端键和地址告知 Bob | Alice 的 RNIC 按键查区域，检查该区域允许远程写入、整个目标范围在界内，再完成地址转换和 DMA |

例如，Alice 授权了 4 KiB，从偏移 4000 写入 64 B，结束偏移为 4064，在区域内。如果从同一位置写入 128 B，结束偏移为 4128，超过 4096，权限检查应拒绝这次请求。即便 `rkey` 正确，传输长度仍是校验的一部分。

### 单边还能做哪些操作？

| 原语 | 数据或结果的方向 | 典型用途 |
| --- | --- | --- |
| READ | Alice 的已注册内存 → Bob 的本地缓冲区 | 已知对象地址时直接拉取数据 |
| WRITE | Bob 的本地缓冲区 → Alice 的已注册内存 | 把数据推入事先约定的槽位 |
| Fetch-and-add / Compare-and-swap | Alice 的 RNIC 对支持的目标字执行原子操作，把旧值返回 Bob | 分配序号或有条件地更新一个状态字 |

单边访问能表达的计算有限。把多个字段写成一个一致的对象、按键查索引或在写入后唤醒消费者，都需要应用设计相应协议。普通 WRITE 与带通知的 WRITE 在 verbs 接口中有明确区分。[PDF 第 60–61 页](../lectures/LEC-18-RDMA/an-introduction-to-modern-networking.pdf#page=60) · [NVIDIA RDMA 编程手册，第 3 章](https://docs.nvidia.com/rdma-aware-networks-programming-user-manual-1-7.pdf)

## 4. 微秒级往返为何仍跑不满网卡？

**延迟与 CPU 占用。** 课件的双边例子给出约 2.2 μs 的往返时间（RTT），前提是接收线程持续轮询 CQ。即便没有请求，忙轮询也会占用一个核。改为中断唤醒可让线程在空闲时休眠，却多了中断处理、调度和恢复执行的时间。课件用 2 μs 与 2 ms 演示这一取舍，具体差距依赖运行环境。普通单边读写进一步省去了远端线程等待和处理每个请求的成本。[PDF 第 52–59 页](../lectures/LEC-18-RDMA/an-introduction-to-modern-networking.pdf#page=52)

**怎样读吞吐图？** 在 16 B 消息处，课件图中 TCP 约为 0.4、双边 RDMA 消息约为 4.4、单边操作约为 8.5，单位都是 **请求/μs**。4.4 请求/μs 即每秒 440 万次，衡量的是一段时间内完成多少请求。消息增大到 2048 B 时，两条 RDMA 曲线约为 1.5 和 2 请求/μs。小消息时看到的近两倍差距会随消息大小变化。[PDF 第 42、84 页](../lectures/LEC-18-RDMA/an-introduction-to-modern-networking.pdf#page=84)

### 在途并发与门铃批处理解决不同瓶颈

1. **串行等待限制提交速率。** 一次只发一个请求，等完成后再发下一个。课件为便于计算假设每次等待 1 μs，一个核即使其余工作都免费，上限也只有每秒 100 万次。课件另一张图给出的机架内完整 RTT 约为 2–5 μs，两处数字服务于不同算例。[PDF 第 99、108–111 页](../lectures/LEC-18-RDMA/an-introduction-to-modern-networking.pdf#page=108)
2. **多个在途请求（outstanding requests）重叠等待。** 提交 A 后切换协程去提交独立的 B、C，完成项回来再恢复相应协程。用平均值估算，所需在途数约为 **目标吞吐 × RTT**。若目标是每秒 1000 万次，RTT 为 2 μs，就需平均约 20 个请求在途。该估算假设有足够的独立工作、队列空间和网卡容量。[PDF 第 112–115 页](../lectures/LEC-18-RDMA/an-introduction-to-modern-networking.pdf#page=112)
3. **Doorbell batching 摊薄提交成本。** 如果每发一个请求都要一次 MMIO，CPU 可能先受 PCIe 访问成本限制。应用可以先在内存写好一批 WQE，再敲一次门铃，让 RNIC 批量取描述符。批量大小为 8 时，门铃数可从 8 次降到 1 次，仍有 8 个逻辑请求。流量稀疏时，为凑满一批而等待会增加延迟。[PDF 第 116–120 页](../lectures/LEC-18-RDMA/an-introduction-to-modern-networking.pdf#page=116)

第 121 页的微基准读取多个 64 B 对象。图中从基线逐步加入协程、增加在途请求（OR）、门铃批处理和被动确认（PA），吞吐从约 100 万升至约 1500 万请求/秒。PA 在该请求协议中省去单独的确认。图中各步的收益取决于这个负载。[PDF 第 121 页](../lectures/LEC-18-RDMA/an-introduction-to-modern-networking.pdf#page=121)

## 5. 连接规模增大时，单边操作和 RPC 怎么选？

### RNIC 的片上 SRAM 能放多少状态？

处理一次单边访问时，RNIC 要找到请求所属的连接，检查允许访问的范围，再把虚拟页映射到物理内存。课件模型把 **连接上下文、权限键表、地址转换页表** 放在主机 DRAM，RNIC 只在片上 SRAM 缓存活跃条目。未命中时，RNIC 须额外走 PCIe 读回元数据，这还会和载荷 DMA 争用带宽。在课件的示意图里，一次未命中约增加 1 μs，相当于一次约 2 μs 单边读耗时的一半。如果两端都未命中，耗时可接近 4 μs。[PDF 第 122–141 页](../lectures/LEC-18-RDMA/an-introduction-to-modern-networking.pdf#page=122)

| 课件案例 | 减少哪类状态或开销？ | 代价或剩余问题 |
| --- | --- | --- |
| FaRM 用大页注册内存 | 1 GiB 用 4 KiB 页需 262,144 个页表项（PTE），用 2 MiB 页只需 512 个，减少 512 倍 | 地址转换表缩小，每个活跃 RC 对端的连接状态仍要维护 |
| LITE 将检查移入内核 | 课件模型采用物理内存访问，由内核做访问控制，缓解 RNIC 上页表和细粒度键的缓存压力 | 每次访问增加内核路径，牺牲一部分旁路收益 |
| FaSST 用 UD 搭建双边 RPC | 一个 UD QP 服务多个对端，减少网卡维护的逐对端连接状态 | 服务端 CPU 要处理请求，应用须处理丢失、超时等情况 |

连接数也应按**每块网卡的活跃工作集**来算。若有 `N` 台机器，每对机器建一条双向 RC 连接，每台就有 `N−1` 个本地 RC 端点。课件的 ConnectX-5 图中，活跃连接从百量级增至数千时，RDMA 读吞吐从约 4300 万降至 2300 万次/秒。后续网卡可借助缓存管理、流水线、更高 PCIe 带宽或动态连接传输缓解压力，曲线随硬件和负载而变。[PDF 第 142–147、154 页](../lectures/LEC-18-RDMA/an-introduction-to-modern-networking.pdf#page=142)

### 为什么让服务器做一点计算，反而可能更快？

以 `get(k)` 为例。客户端知道索引位置，但值存放在另一个地址。假设索引和值均在服务器内存中，且无可用的客户端缓存。[PDF 第 148–153 页](../lectures/LEC-18-RDMA/an-introduction-to-modern-networking.pdf#page=148)

| 实现 | 第一次往返 | 后续工作 | 单次查询共需 |
| --- | --- | --- | --- |
| 两次单边 READ | 客户端读索引，得到值的地址 A | 客户端才能发起 `READ(A)` 读取值 | 2 个网络 RTT |
| 一次双边 RPC | 客户端发 `get(k)`，服务器本地查索引、取值并回复 | 客户端收到的回复直接包含值 | 1 个网络 RTT |

第二次 READ 的地址依赖第一次的结果，增加并发能与**其他查询**重叠，却消不掉**这次查询**的依赖。若客户端已知稳定的值地址，一次 READ 就够，还可省下服务端 CPU。选择取决于地址是否已知、要串行几次网络往返、远端能否承担计算，以及连接状态能否留在 RNIC 缓存中。

RPC 的回复也能帮助 FaSST 检测异常。如果期限内没有收到回复，客户端就知道结果仍未确认。超时可能是请求丢了，也可能是回复丢了。对带副作用的操作，若协议选择重试，还需考虑重复执行。流控可减少丢包，UD 本身仍不提供可靠交付。[PDF 第 146–147 页](../lectures/LEC-18-RDMA/an-introduction-to-modern-networking.pdf#page=146)

## 6. GPU 内存之间怎样做同一次复制？

把 Bob 的 `src` 和 Alice 的 `dst` 都移到 GPU 显存（HBM）后，前面的 WRITE 要分两条路径追踪。**RNIC 能从哪里 DMA 读写载荷？谁能向 RNIC 提交请求并观察完成？** [PDF 第 155–174 页](../lectures/LEC-18-RDMA/an-introduction-to-modern-networking.pdf#page=155)

| 课件中的路径 | 载荷经过哪里 | 谁提交并检查完成 |
| --- | --- | --- |
| 主机内存中转 | 发送端 HBM → 主机 DRAM → RNIC → 网络 → RNIC → 主机 DRAM → 接收端 HBM | CPU 组织拷贝与提交，再通知 GPU |
| GPUDirect RDMA，CPU 代理提交 | 两端 RNIC 经 PCIe 点对点 DMA 直接访问各自 GPU 的 HBM | GPU 通知 CPU 代理线程，代理提交请求、查询完成并报告给 GPU |
| GPU 发起的 RDMA（课件的 IBGDA 路径） | 同样直接在 RNIC 与 HBM 之间 DMA | GPU 的流式多处理器（SM）写工作项、敲门铃并检查完成 |

**数据路径。** 课件的 GPUDirect 配置中，GPU 通过 PCIe BAR1 暴露可访问的显存窗口，平台支持设备间的 peer-to-peer DMA，驱动在注册 GPU 缓冲区时建立网卡所需的映射。这样发送端省去一次 HBM → DRAM，接收端省去一次 DRAM → HBM。[PDF 第 158–161 页](../lectures/LEC-18-RDMA/an-introduction-to-modern-networking.pdf#page=158)

**提交路径。** 即使载荷已能直达 HBM，大量小消息仍可能受单个 CPU 代理的提交速率限制。在课件的 IBGDA 例子中，工作队列和 CQ 放在 HBM，门铃寄存器映射到 GPU 可访问的地址空间。SM 先写 WQE，通过内存栅栏确保 RNIC 能看到完整描述符，再写门铃。RNIC 取出 WQE、搬运载荷，最后把完成项写回供 GPU 检查。先发布描述符、后通知设备的顺序，正是门铃机制能正确工作的前提。[PDF 第 162–174 页](../lectures/LEC-18-RDMA/an-introduction-to-modern-networking.pdf#page=162) · [NVIDIA 对 IBGDA 工作流程的说明](https://developer.nvidia.com/blog/improving-network-performance-of-hpc-systems-using-nvidia-magnum-io-nvshmem-and-gpudirect-async/)

## 7. 复习自测

1. **Alice 注册了接收缓冲区，Bob 就能直接 SEND 给她吗？** 对本讲的普通 RC SEND，Alice 还要投递接收工作请求，网卡才知道这条消息放在哪里。若 Bob 改用普通 WRITE，则需要目标地址和有效的远程写权限。
2. **Bob 收到普通 WRITE 的成功完成，能否据此判断 Alice 已经处理了数据？** 完成项报告这次传输的状态。Alice 的 CPU 可以全程空闲。若要确认业务处理结束，需要由应用协议传达这一事实。
3. **单个 CPU 核以“发一个、等一个”的方式工作，每次等 2 μs，一秒最多完成多少次？** 理想上限为 50 万次。若每秒要完成 500 万次且平均 RTT 仍为 2 μs，平均需有约 10 个请求在途。
4. **改用大页后，大量 RC 连接还会拖慢网卡吗？** 可能。大页减少地址转换条目，连接上下文仍占用片上缓存。活跃连接足够多时仍会产生额外的 PCIe 读。
5. **一个查询要先读远端索引，再读它指向的值。把两个 READ 一起敲门铃能省一个 RTT 吗？** 第二个 READ 此时还没有目标地址。可将整个查询交给服务器执行，用一次请求与回复完成。
6. **性能剖析显示载荷已经绕过主机 DRAM，但 CPU 代理仍然很忙，两者矛盾吗？** 可以同时发生。GPUDirect RDMA 缩短载荷路径，代理仍可能为每条消息提交工作、检查完成。GPU 直接发起的路径才把这些逐请求动作移到 SM。
