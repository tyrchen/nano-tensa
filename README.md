# nano-tensa

一台很小但完整的 AI 引擎:既能训练,也能推理。它在 Mac 的 GPU 上从零学写唐诗,全部代码一次就能读完。这是课程《从零写一台 AI 引擎》用的代码,第 1 集讲的就是它;`e01` 标签是那时的样子。

没有用任何机器学习框架。矩阵乘法、Transformer、反向传播、优化器、KV 缓存都写在这里,依赖只有 Metal 的 Rust 绑定。

## 运行

需要一台 Apple 芯片的 Mac 和最新稳定版 Rust。在仓库目录里运行:

```sh
cargo run --release train                # 从头训练 3000 步
cargo run --release write 春风           # 接着“春风”写一首诗
cargo run --release write 春风 0.8 1     # 指定温度和种子,每次结果一样
cargo run --release bench                # 测矩阵乘法的速度
cargo run --release limits               # 这块芯片上最快能写多快;后面加上模型文件夹,就算那个模型
cargo run --release --example teach      # 让它单独练一首《静夜思》,看它几步背会
cargo run --release --example line       # 猜一条直线、量误差、往回推:让程序自己越猜越准
cargo run --release --example count      # 不用跑模型,先数清每种计算要做几次、搬多少字节
cargo run --release --example limits     # 量出这块芯片的两条上限:算得多快,搬得多快
cargo run --release --example limits_check -- <模型文件夹>  # 让真的引擎跑一遍,看离上限还有多远
cargo run --release --example gap -- <模型文件夹>  # 我们自己的引擎写一个 token,时间一段一段拆开看
cargo run --release --example gap -- <模型文件夹> 7  # 换上第 7 集的矩阵乘法,同样拆一遍
cargo run --release --example gap -- <4 比特文件夹> 9  # 权重压成 4 比特以后,再拆一遍
cargo run --release --example bits -- <模型文件夹> <标准答案文件夹>  # 权重压掉以后,模型变差多少
cargo run --release --example decode     # 一边搬一边解开 4 比特的权重:一步一步写快,离上限多远
cargo run --release --example gap -- <模型文件夹> 10  # 注意力不再写分数表,缓存原地长大,再拆一遍;4 比特的文件夹后面写 9 10
cargo run --release --example attend     # 注意力一步一步改:写一个字往回看,一整段文章正着算和倒着算
cargo run --release --example attend -- step <模型文件夹>  # 训练一整步,文章越来越长:多少时间,多少内存
cargo run --release --example fuse       # 把几步小计算并成一个内核:并几步快多少,一条小命令要多久,编译多久赚回来
cargo run --release --example fuse -- token <模型文件夹> <4 比特文件夹>  # 写一个 token,四种并法各要多久;换成 step 是训练一步
cargo run --release --example gap -- <模型文件夹> 11  # 小计算并起来以后,再拆一遍;4 比特的文件夹后面写 9 11
cargo run --release --example replay     # 录一次反复放的执行器:先查它对不对,再种下几种错,看抓不抓得住
cargo run --release --example replay -- count <模型文件夹> <4 比特文件夹>  # 不看钟:几条命令、几轮、几道屏障、中间结果占多少内存
cargo run --release --example replay -- token <模型文件夹> <4 比特文件夹>  # 写一个 token,CPU 和 GPU 谁在等谁;换成 step 是训练一步,strip 是离上限多远
cargo run --release --example peak -- check                 # 混合精度:先查它对不对,再种下几种错,看抓不抓得住;不用模型
cargo run --release --example peak -- count <模型文件夹>     # 不看钟:训练一步每一块的字节、乘法和天花板,每一级梯子占多少内存
cargo run --release --example peak -- answers <模型文件夹> <标准答案文件夹>  # 每种精度的梯度和 6 步损失,和第 5 集的标准答案比
cargo run --release --example peak -- nano                  # 小模型训练 1000 步,FP32 和混合精度的损失曲线;每次跑一种,跑齐了写文件
cargo run --release --example tune -- data  # 教真模型一样新本事:先看教材和考题;别的步骤写在 examples/tune/main.rs 开头
cargo run --release --example gap -- <模型文件夹> 14  # 旁边挂着学来的一小份,再拆一遍
cargo run --release serve <模型文件夹> [端口] [缓存 GB]  # 开一个服务,同时回答很多人
cargo run --release --example serve -- paper <模型文件夹>  # 很多人一起问:上限在哪里,每种排法要走几趟,只数不量
cargo run --release --example serve -- check <模型文件夹> <4 比特文件夹>  # 48 个人一起问,每个人听到的和一个人的时候一样吗;再种六个错
sh examples/serve/measure.sh <模型文件夹> <4 比特文件夹>  # 第 15 集的全部时间
cargo run --release all <模型文件夹> <例子> <检验> [步数] [端口]  # 教一样新本事,在内存里压成 4 比特,马上开服务,中间不写文件
cargo run --release --example whole      # 整台引擎接起来以后:每一处接得值不值,新内核有没有用,各集的数排成一张表;步骤写在 examples/whole/main.rs 开头
sh examples/whole/measure.sh <模型文件夹> <4 比特文件夹>  # 第 16 集的全部时间
cargo run --release --example matmul     # 矩阵乘法一步一步改快:每一步快多少,离上限多远,为什么
cargo run --release --example rulers     # 几把量错的尺子,各错多少;写进 film/rulers.json
cargo run --release --example learn      # 三种学习率、几种写错的训练、一首诗改动了哪些数(约二十多分钟)
cargo run --release --example assemble   # 拿掉一个零件重新训练、看每个头在看什么、换温度、种错缓存(约一小时)
cargo run --release --example pace -- 3  # 每集结尾报的两个数:每秒写几个字,训练一步多久
cargo run --release --example pace -- 6 out/qwen3  # 同样两个数,换成公开模型
sh examples/speed.sh 3                   # 重测第 3 集的全部时间,只改写 film/cache.json 和 film/pace.json
python3 examples/cuda/run.py             # 在英伟达显卡上:八组实验,从两条上限到 CUDA Graph
python3 lessons/08/run.py --features solution  # 在英伟达显卡上:矩阵乘法的梯子,和你这块卡的上限比
cargo run --release --example check      # 张量、步长、自动求导,再种六个错,看哪种检查能抓住
cargo test --release                     # 检查每一步算得对不对
```

在 M5 Pro(20 核 GPU)上,训练一次用了 4 到 5 分钟。别的机器没有测过。

### 和一个公开模型聊天

同一台引擎也能装上 [Qwen3-0.6B](https://huggingface.co/Qwen/Qwen3-0.6B)(Apache-2.0)。先下载三个文件,共 1.5 GB:

```sh
mkdir -p out/qwen3 && cd out/qwen3
for f in config.json tokenizer.json model.safetensors; do
  curl -LO https://huggingface.co/Qwen/Qwen3-0.6B/resolve/c1899de289a04d12100db370d81485cdf75e47ca/$f
done
cd ../..
cargo run --release chat out/qwen3
```

聊天时 GPU 上大约占 2.4 GB。它很小,常识经常答错;引擎算得对不对,见 `film/notes-05.md`。

第 9 集起,权重可以压成 4 比特,在 GPU 上占 0.34 GB(读问题的一瞬间会到 1.1 GB),写得也更快。答案会变差一些,差多少见 `film/notes-09.md`:

```sh
cargo run --release four out/qwen3 out/qwen3-four
cargo run --release chat out/qwen3-four
```

第 14 集起,可以教它一样新本事。原来的权重不动,只学旁边很小的一份,学完存成一个小文件。例子一行一个:问题,制表符,答案;检验用的例子不能和教的重复。停下来再运行同一条命令,会接着学:

```sh
cargo run --release --example tune -- data       # 我们自己出的教材:藏头诗,记账
cargo run --release tune out/qwen3 out/tune/poem-train.tsv out/tune/poem-held.tsv out/poem.safetensors
cargo run --release chat out/qwen3 1 out/poem.safetensors        # 带着小文件聊天,换一个文件就换一样本事
cargo run --release fold out/qwen3 out/poem.safetensors out/qwen3-poem  # 或者折进权重,存成一个完整的模型
```

### 同时回答很多人

第 15 集起,同一台引擎可以开成一个服务,只在这台机器上能访问。权重搬一遍,这一趟里的人都写出一个字;说过的开头不再算第二遍;还会从已有的文字里猜后面几个字。问的格式是很多聊天程序都认得的那一种:

```sh
cargo run --release serve out/qwen3-four 8015 4    # 端口 8015,缓存 4 GB
curl -N http://127.0.0.1:8015/v1/chat/completions -H 'Content-Type: application/json' \
  -d '{"stream":true,"messages":[{"role":"user","content":"天为什么是蓝的?"}]}'
```

认得的有 `messages`、`stream`、`max_tokens`、`temperature`、`seed`。不认得的(比如 `tools`、`stop`、`top_p`)会直接说不认得。它没有密码,也不加密,不要放到网上去。

### 另一家的模型,和从教到回答的一条命令

第 16 集起,引擎还认得 [ERNIE-4.5-0.3B](https://huggingface.co/baidu/ERNIE-4.5-0.3B-PT)(Apache-2.0,0.72 GB)。下载同样三个文件,前面的命令换个文件夹就能用:聊天、压成 4 比特、教、开服务。

一条命令,教完马上回答:

```sh
cargo run --release all out/qwen3 out/tune/poem-train.tsv out/tune/poem-held.tsv 100 8015
```

它不认得的模型会直接拒绝。要自己加一个模型或者一个内核,照着 `lessons/16/TASK.md` 末尾的单子走。

## 作业

第 2 集起每集有一份作业,在 `lessons/` 里:关键的几处空着,测试已经写好,还有一份可以直接交给 AI 的任务说明。用法见 `lessons/README.md`。第 5 集的作业就是装上面这个公开模型;第 6 集的作业算出它在你的芯片上最快能跑多快,第 7 集的作业把矩阵乘法写快,第 8 集的在英伟达显卡上再来一遍,没有显卡也能做,第 9 集的作业把权重压成 4 比特,第 10 集的作业让注意力不再写那张分数表,第 11 集的作业写一个小编译器,把几步小计算并成一个内核,第 12 集的作业写一个执行器,录一次,反复放,第 13 集的作业让乘法读 16 位的数,和还是 32 位,第 14 集的作业教它一样新本事,原来的权重一位不动,第 15 集的作业写调度器,决定谁进下一趟,第 16 集的作业加一个内核、一个模型,然后就由你自己往上加。测试都不用下载它。

## 从哪里读起

| 文件 | 讲什么 |
| --- | --- |
| `src/kernels.metal` | GPU 上的全部计算,第一个就是矩阵乘法:一个线程算一格 |
| `src/gpu.rs` | 显存,以及怎样把计算交给 GPU |
| `src/product.rs` | 哪种形状的矩阵乘法用哪个内核,全在这里决定 |
| `src/blocks.metal` | 用 GPU 里的矩阵单元做矩阵乘法。要 macOS 26 以上,没有的话引擎用别的内核 |
| `src/attention.rs` | 注意力走哪条路,缓存怎么原地长大 |
| `src/attention.metal` | 写一个字时的注意力:一边比、一边混,不写分数 |
| `src/attention_blocks.metal` | 一整段文章的注意力,正着算和倒着算,一块一块地算。也要 macOS 26 以上 |
| `src/fuse.rs` | 小编译器:哪几步小计算能并成一道,当场写出 GPU 程序 |
| `src/by_hand.metal` | 编译器做不好的几处,人写的内核 |
| `src/replay.rs` | 执行器:哪几条命令同时跑,在哪里等,结果放在哪里,录音什么时候还能放 |
| `src/mixed.rs`、`src/mixed.metal` | 混合精度:乘法读 16 位,和、损失和优化器存的权重是 32 位;放大损失;一遍走完的优化器;攒梯度 |
| `src/ahead.rs` | 放录音写字,让 GPU 自己挑下一个 token,不用等 CPU |
| `src/learner.rs` | 放录音训练 |
| `src/timeline.rs` | CPU 和 GPU 用同一只钟,记下谁在什么时候做什么 |
| `src/tape.rs` | 每种运算怎么往前算,又怎么把梯度传回来 |
| `src/model.rs` | 用这些运算搭出 Transformer |
| `src/data.rs` | 诗和数字互相转换,分批 |
| `src/train.rs` | 训练循环和 AdamW |
| `src/write.rs` | 一个字一个字地写,用上 KV 缓存 |
| `src/bench.rs` | 测速 |
| `src/json.rs` | 读公开模型的设置和词表 |
| `src/weights.rs` | 从 safetensors 文件里取出权重 |
| `src/words.rs` | 分词:从字节开始,一对一对粘起来 |
| `src/chat.rs` | 对话格式和聊天 |
| `src/small.rs` | 挂在权重旁边的两块薄矩阵:怎么学,怎么存,怎么折进去 |
| `src/tune.rs` | 教一个公开模型:例子、只算答案的损失、训练循环 |
| `src/serve.rs` | 很多人一起问:谁进这一趟,缓存放在哪几块,内存不够谁让,猜的字收下几个 |
| `src/crowd.rs` | 一趟算完所有人的,每一行是某个人的一个 token |
| `src/crowd.metal`、`src/crowd_blocks.metal` | 各看各的缓存的注意力;几行一起乘 4 比特的权重 |
| `src/together.rs` | 接起来:用 16 位的乘法教,在内存里折好、压好,马上开服务 |
| `src/dice.rs`、`src/drop.metal` | 第 16 集加的内核:学的时候随便丢掉一些数 |
| `src/server.rs` | 一个小 HTTP 服务,一个字一个字地回答 |
| `src/limits.rs` | 在纸上数一遍,再量芯片的两条上限:最快能有多快 |

模型有 421 万个参数:4 层,4 个头,宽 256,一次最多看 64 个字,字表 4,096 个字。

## 它能做到什么

训练前,它写出来的是乱码。训练后,它知道一句五个字或七个字、写四句或八句,也会用唐诗里常见的词。但它不懂自己在写什么:单看一句往往像诗,连起来经常不通,押韵也不稳定。

训练时的样例、损失曲线和一次计算的完整数字都在 `film/` 里,说明见 `film/notes.md`。

## 数据

诗来自 [Werneror/Poetry](https://github.com/Werneror/Poetry)(MIT 许可),清洗后有 28,536 首用来训练,1,475 首用来检验。来源、清洗办法和许可见 `data/SOURCE.md`。

## 许可

代码用 [MIT 许可](LICENSE)。
