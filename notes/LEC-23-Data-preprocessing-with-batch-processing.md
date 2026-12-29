# LEC 23 · 用分布式批处理预处理训练语料（Data preprocessing with batch processing）

> SE3331 / CSE-fa26 · [课程讲义《Distributed computing and batch processing》][slides]
>
> 页码按 PDF 阅读器计数。全文件共 122 页，含目录、48 张幻灯片及其分步动画。

同一篇网页在分片 S1、S2 各有一份。两台机器各做一次本地去重，两份都会留下。要在全库只保留一份，程序可以把正文指纹用作 Map 的输出键。**MapReduce 会把相同键的所有值交给同一次 Reduce 调用**，无论它们来自哪个分片。这样，一次批处理作业（batch job）就能读入整批网页，输出一份去重后的语料。[PDF 第 19–21 页][rpc] · [PDF 第 29 页][interface]

## 1. 一遍语料扫描有多贵？

FineWeb 从 96 个 Common Crawl 快照抽取网页正文。镜像网站可能逐字复制一篇文章，旅行广告则可能只替换模板里的地名。前者可以做**精确去重**，逐字相同的正文留一份。后者属于**近重复**，FineWeb 的实际流程也要识别这类文档。表中数字是各步之后保留的 token 数，$1\text{ T}=10^{12}$。[PDF 第 14–16 页][corpus] · [PDF 第 93 页][fineweb]

| 处理环节 | 保留的 token |
| --- | ---: |
| 抽取正文，按 URL、语言和基本质量过滤 | 36 T |
| 去除近重复文档 | 20 T |
| 进一步按质量过滤，得到 FineWeb 语料 | 15 T |
| 用教育质量分类器打分，筛出子集 | 1.3 T |

仅去重一步就去掉约 $16/36\approx44\%$ 的 token。重复还会改变训练效果。课件引用的实验把一小部分数据反复加入训练集，让它占训练 token 的 10%。其中一种设置把 0.1% 的数据重复 100 次，8 亿参数模型的测试损失退化到约 4 亿参数对照模型的水平。[PDF 第 14–15 页][corpus]

单机做精确去重，可以给每篇文档计算短指纹（hash），按指纹排序，让相同文档相邻，再从每组取一份。按课件的 **4 字节/token** 估算，36 T 个 token 约占 **144 TB**。即使能以 1 GB/s 连续读取，一遍也要约 40 小时。放不进内存的排序还要把中间结果写出、读回。Google File System（GFS）能分散存储这些输入，计算也需要随之拆开。[PDF 第 17–18 页][single]

## 2. 为什么把任务通过 RPC 发出去还不够？

把输入切成 $M$ 个分片，通过远程过程调用（RPC）让多台机器并行做本地去重，可以缩短扫描时间。跨分片的副本却都会留下。如果让所有机器把保留的 `(指纹, 正文)` 发回客户端，分片内重复很少时，客户端还得接收接近整份语料，再独自做一次合并。[PDF 第 19–21 页][rpc]

单芯片的频率和核心数有物理上限。把作业扩展到集群，程序就要**划分工作、跨机传输数据、协调任务依赖、从故障恢复，并尽量就近读取数据**。例如，一万台机器中有一台迟迟没有回复，客户端要判断何时重试。如果它只是分到更大的分片，其余机器还可能一直空等。Google 的 MapReduce（Dean 与 Ghemawat，OSDI 2004）给出受限的批处理接口，让运行时知道哪些工作可以并行、哪些输入需要汇合、哪一段可以重跑。[PDF 第 3–13 页][devices] · [PDF 第 22–28 页][framework]

## 3. MapReduce 怎样让跨分片的副本相遇？

**输入分片（shard）决定谁读这篇文档，中间分区（partition）决定谁汇总这个键。** 用户提供 Map 和 Reduce 两个函数。Map 读取输入记录，可以发出零个或多个中间键值对。Reduce 每次收到一个键及其全部值。课件用下面的伪代码做精确去重。[PDF 第 29–35 页][interface]

```text
map(document):
    emit(fingerprint(document), document)

reduce(fingerprint, documents):
    emit(fingerprint, first(documents))
```

课件跟踪了两个输入分片中的五条记录。表中用文档 ID 代指正文，同一行出现两个 ID 时，它们的正文逐字相同。[PDF 第 61 页][dedup-example]

| Map 发出的指纹 | 来自 S1 | 来自 S2 | Reduce 后图中保留的文档 |
| --- | --- | --- | --- |
| `12ab` | d63 | d95 | d95 |
| `4c7e` | d17 | d88 | d17 |
| `a31f` | d42 | — | d42 |

两个分片都用同一个分区函数，例如 $p(k)=\operatorname{hash}(k)\bmod R$，其中 $R$ 是 Reduce 分区数。因此，d63 和 d95 的键 `12ab` 一定落到同一分区。一个分区可以容纳许多键，按键排序又让每个键的值连续出现，Reduce 就能逐组取一份。示例假设这几篇不同正文的指纹互异。若要求严格的精确去重，还应在同指纹组内核对正文，给每种不同正文各留一份，以处理哈希碰撞。[PDF 第 29 页][interface] · [PDF 第 49–56 页][shuffle]

## 4. 中间数据究竟经过哪些机器？

1. **切分并调度。** 客户端提交作业，输入分为 $M$ 个分片，协调者（master）给空闲的执行节点（worker）分配 Map 或 Reduce 任务。课件以 64 MB 分片匹配一个 GFS chunk。$M$ 是 Map 任务数，一台 worker 可以接连处理多个分片。[PDF 第 45–47 页][execution]
2. **Map 写本地盘。** Map worker 读取自己的分片，把用户函数发出的键值对先缓存在内存，再按分区函数写到本地磁盘的 $R$ 个区域，并向 master 报告位置。[PDF 第 48–49 页][map-disk]
3. **Shuffle 拉取并排序。** 负责分区 $r$ 的 Reduce worker 从 master 得知位置，直接向各个 Map worker 拉取属于 $r$ 的部分，按键排序、归并。同键的所有值由此聚齐。master 传递任务和位置，正文沿 worker 之间的连接传输。[PDF 第 49–53 页][shuffle]
4. **Reduce 写入 GFS。** 框架为每个不同的键调用一次 Reduce，把该分区的结果依次写入一个输出文件。所有任务完成后，master 通知客户端，作业返回 $R$ 个结果文件。[PDF 第 54–57 页][reduce-output]

换一道题时，最值得先定的是**哪些记录需要用同一个键汇合**。逐行筛选则可以只用 Map 完成。[PDF 第 62–63 页][other-jobs]

| 任务 | Map 发出什么 | Reduce 做什么 |
| --- | --- | --- |
| 词频统计 / URL 访问计数 | 每次出现发出 `(词, 1)` / `(URL, 1)` | 把同键的计数相加 |
| 倒排索引 | 对一篇文档中的每个不同词发出 `(词, 文档 ID)` | 为每个词整理出有序的文档 ID 列表 |
| 反向链接图 | 每条链接发出 `(目标网页, 来源网页)` | 为每个目标收集指向它的来源 |
| 分布式 grep | 输出匹配模式的行 | 原样输出匹配行 |

课件引用原论文的索引案例，改用 MapReduce 后，这部分代码从约 3,800 行缩至约 700 行。分区传输、调度和重试都可以在不同作业之间共用同一套实现。[PDF 第 118–120 页][mr-summary]

## 5. 机器掉线或变慢时，作业怎样继续？

恢复范围取决于**结果存在哪里**。GFS 用副本保存输入和最终输出，Map 的中间结果只写在执行它的 worker 本地。对给定输入产生相同结果、没有外部副作用的任务，运行时可以安全地重新执行。[PDF 第 48–49 页][map-disk] · [PDF 第 65–70 页][worker-failure]

| 遇到的情况 | 运行时的处理 |
| --- | --- |
| Worker 心跳超时 | Master 将进行中的任务重新分配。若这台机器的本地 Map 结果随之不可读，即使 Map 已报告完成，也要重跑以供后续 Reduce 拉取。已提交到 GFS 的 Reduce 输出仍可使用。 |
| Master 宕机 | 课件给出的恢复方案定期将任务状态（空闲、执行中、已完成）和中间文件位置写成 GFS 检查点。新 master 从最近一次检查点恢复调度。[PDF 第 71–79 页][master-failure] |
| 同一条坏记录反复触发崩溃 | 应先修复处理函数。若作业允许略过坏输入，worker 可在崩溃时用 UDP 上报记录序号。master 两次看到同一记录致错后，指示下一次执行跳过它，输出也会缺少该记录。[PDF 第 80 页][bad-records] |

- **远程读取占满带宽。** GFS 的一个 chunk 通常有三个副本。master 优先把 Map 调度到持有该块的机器。若 C1 在机器 1、C2 在机器 2，就让两台各读自己的块，这样可以省掉两次跨机输入读取。按键重分区时仍可能需要网络传输。[PDF 第 81–87 页][locality]
- **少数慢任务拖住收尾。** 磁盘变慢或同机其他作业争用资源，都可能产生拖尾任务（straggler）。接近阶段末尾时，框架可在空闲机器上为剩余任务启动备份副本，采用先完成的结果。课件引用的排序实验中，关闭备份执行后，完成时间增加了 44%。[PDF 第 88 页][backup]

## 6. Spark 怎样把四步语料处理连起来？

把过滤、去重、再过滤、分类分别写成四个 MapReduce 作业时，过滤和分类可以逐文档决定去留，去重需要按键汇合。MapReduce 的 master 一次只看见一个作业。在**三个作业交界处**，前一个作业都要将当时的全部结果写入 GFS，由 GFS 建立副本，下一个作业再把数据读回。每个作业还要启动一组 worker。[PDF 第 93–98 页][job-chain]

Spark 的**弹性分布式数据集**（Resilient Distributed Dataset，RDD）是按分区组织的不可变数据集合。下面仍用精确去重简化实际流程，`keep_one` 从两份相同正文中保留一份。[PDF 第 99–104 页][spark]

```python
docs = sc.textFile(input_path).filter(base_filter)
keyed = docs.map(lambda doc: (fingerprint(doc), doc))
unique = keyed.reduceByKey(keep_one).values()
selected = unique.filter(quality_ok).filter(education_score_ok)
selected.saveAsTextFile(output_path)
```

`map`、`filter`、`reduceByKey` 都是惰性的**变换（transformation）**，先记录父 RDD 和所用函数。最后的 `saveAsTextFile` 是触发计算的**动作（action）**。此时 driver 已经掌握整个作业的有向无环图（DAG），可以复用 worker，让相邻变换流水执行，中间分区按需留在内存。去重处仍要 shuffle，但四个业务环节可以在一个作业内完成，省下三次经 GFS 交接整份语料的成本。[PDF 第 99–104 页][spark]

**丢了一个分区，究竟要往回算多远？** RDD 记录的父子依赖和变换函数称为**血缘（lineage）**。沿下游看，能知道当前作业还有谁要读这个分区。沿上游走，能找到重建所需的数据与函数，直到遇到仍可读的分区、GFS 输入块或检查点。[PDF 第 103–107 页][lineage]

| 依赖 | 以本讲的流水线为例 | 恢复一个子分区的代价 |
| --- | --- | --- |
| 窄依赖（narrow） | 逐文档的 `filter` 只读对应的一个父分区 | 如果该父分区还在，重跑它上面的过滤即可 |
| 宽依赖（wide） | 按指纹去重时，每个父分区都可能向同一个 Reduce 分区发送记录 | 要重新取得各父分区对该桶的贡献。若上游数据也已丢失，重算范围可能扩大到整个上游阶段 |

在代价高的 shuffle 后给 RDD 做**检查点（checkpoint）**，可以用一次持久化写入换取更短的恢复路径。这里保存的是分区数据，前面 master 的检查点保存的是调度状态。[PDF 第 108–112 页][dependencies]

## 7. 为什么分类器还需要 Ray actor？

RDD 解决了阶段之间如何传递和恢复语料。到了教育质量分类这一步，还有另一笔开销。若在每个无状态任务内初始化模型，同一张 GPU 连续处理四批文档，也要把同一组权重加载四次。Spark 已经复用了 worker 进程，函数内临时创建的模型仍可能随着任务结束而释放。[PDF 第 113–115 页][classifier]

Ray 提供两种接口。**Task** 是一次无状态的远程函数调用，适合独立处理输入。**Actor** 是能连续接收方法调用的有状态对象。课件里的 `Classifier` 用 `@ray.remote(num_gpus=1)` 申请一张 GPU，在构造函数中把模型载入显存。随后把多个批次发给**同一个 actor** 的 `score(batch)`，这些调用就能复用同一份权重。若加载耗时 $L$、每批计算耗时 $C$，在一张 GPU 上顺序处理四批的用时便从 $4L+4C$ 降到 $L+4C$。[PDF 第 115–116 页][actor]

## 复习自测

1. **有 100 个 Map 任务、8 个 Reduce 分区。一个 Reducer 最多要从多少个 Map 任务取数据？把分区数翻倍能分摊一个热门键吗？** 最多 100 个，各取属于自己的那个分区。即使把分区数从 8 加到 16，占全部记录一半的热门键仍会把它的值都送到同一个 Reducer。
2. **若四个 MapReduce 作业之间都经 GFS 交接，按 4 字节/token，三次交接合计有多少逻辑读写量？** 按表中的规模，36 T、20 T、15 T 各写一次、读一次，共 $2\times(36+20+15)\times4=568$ TB。这个估算只计中间语料，实际复制和编码还会改变物理 I/O 量。
3. **去重结果已做 RDD 检查点，分类器所在机器随后宕机。哪些工作可以复用？** 语料处理可以从已保存的去重分区接着算，省去上游 shuffle。若 GPU 上那份权重随机器丢失，在另一台机器新建分类器 actor 时要重新加载模型，之后的批次再共享它。

[slides]: ../lectures/LEC-23-Data-preprocessing-with-batch-processing/distributed-computing-and-batch-processing.pdf
[devices]: ../lectures/LEC-23-Data-preprocessing-with-batch-processing/distributed-computing-and-batch-processing.pdf#page=3
[corpus]: ../lectures/LEC-23-Data-preprocessing-with-batch-processing/distributed-computing-and-batch-processing.pdf#page=14
[fineweb]: ../lectures/LEC-23-Data-preprocessing-with-batch-processing/distributed-computing-and-batch-processing.pdf#page=93
[single]: ../lectures/LEC-23-Data-preprocessing-with-batch-processing/distributed-computing-and-batch-processing.pdf#page=17
[rpc]: ../lectures/LEC-23-Data-preprocessing-with-batch-processing/distributed-computing-and-batch-processing.pdf#page=19
[framework]: ../lectures/LEC-23-Data-preprocessing-with-batch-processing/distributed-computing-and-batch-processing.pdf#page=22
[interface]: ../lectures/LEC-23-Data-preprocessing-with-batch-processing/distributed-computing-and-batch-processing.pdf#page=29
[dedup-example]: ../lectures/LEC-23-Data-preprocessing-with-batch-processing/distributed-computing-and-batch-processing.pdf#page=61
[execution]: ../lectures/LEC-23-Data-preprocessing-with-batch-processing/distributed-computing-and-batch-processing.pdf#page=45
[map-disk]: ../lectures/LEC-23-Data-preprocessing-with-batch-processing/distributed-computing-and-batch-processing.pdf#page=48
[shuffle]: ../lectures/LEC-23-Data-preprocessing-with-batch-processing/distributed-computing-and-batch-processing.pdf#page=49
[reduce-output]: ../lectures/LEC-23-Data-preprocessing-with-batch-processing/distributed-computing-and-batch-processing.pdf#page=54
[other-jobs]: ../lectures/LEC-23-Data-preprocessing-with-batch-processing/distributed-computing-and-batch-processing.pdf#page=62
[worker-failure]: ../lectures/LEC-23-Data-preprocessing-with-batch-processing/distributed-computing-and-batch-processing.pdf#page=65
[master-failure]: ../lectures/LEC-23-Data-preprocessing-with-batch-processing/distributed-computing-and-batch-processing.pdf#page=71
[bad-records]: ../lectures/LEC-23-Data-preprocessing-with-batch-processing/distributed-computing-and-batch-processing.pdf#page=80
[locality]: ../lectures/LEC-23-Data-preprocessing-with-batch-processing/distributed-computing-and-batch-processing.pdf#page=81
[backup]: ../lectures/LEC-23-Data-preprocessing-with-batch-processing/distributed-computing-and-batch-processing.pdf#page=88
[job-chain]: ../lectures/LEC-23-Data-preprocessing-with-batch-processing/distributed-computing-and-batch-processing.pdf#page=93
[spark]: ../lectures/LEC-23-Data-preprocessing-with-batch-processing/distributed-computing-and-batch-processing.pdf#page=99
[lineage]: ../lectures/LEC-23-Data-preprocessing-with-batch-processing/distributed-computing-and-batch-processing.pdf#page=103
[dependencies]: ../lectures/LEC-23-Data-preprocessing-with-batch-processing/distributed-computing-and-batch-processing.pdf#page=108
[classifier]: ../lectures/LEC-23-Data-preprocessing-with-batch-processing/distributed-computing-and-batch-processing.pdf#page=113
[actor]: ../lectures/LEC-23-Data-preprocessing-with-batch-processing/distributed-computing-and-batch-processing.pdf#page=115
[mr-summary]: ../lectures/LEC-23-Data-preprocessing-with-batch-processing/distributed-computing-and-batch-processing.pdf#page=118
