# 作业

每一集留一份作业。每份作业都装在同一台引擎上,不另写一个小程序。

```sh
cargo test --release --example lesson-02                       # 跑第 2 集的测试,没写之前全部失败
cargo run  --release --example lesson-02                       # 用你写的零件训练 300 步
cargo test --release --example lesson-02 --features solution   # 换成参考答案,全部通过
```

别的集把 `lesson-02` 换成那一集的号,比如 `lesson-03`。先读那一集文件夹里的 `TASK.md`。可以自己写,也可以把它交给 AI。

## 文件怎么放

一份作业只放这一集要写的文件,别的都直接用 `src/` 里的:

| 文件 | 内容 |
| --- | --- |
| `TASK.md` | 任务说明:做什么、怎么算做完、小心什么 |
| `main.rs` | 把引擎拼起来:这一集的文件用文件夹里的,其余的指向 `src/` |
| `tape.rs`、`train.rs`、`model.rs`、`write.rs`、`weights.rs`、`words.rs`、`chat.rs`、`limits.rs`、`product.rs`、`four.rs`、`attention.rs`、`fuse.rs`、`replay.rs`、`mixed.rs`、`small.rs`、`tune.rs`、`serve.rs`、`dice.rs`、`crowd.rs`、`*.metal` | 起点,每集只有其中几个。`>>>` 和 `<<<` 之间是要你写的 |
| `tests.rs` | 测试,先写好了 |
| `wrong.json` | 几种常见的错,用来检查测试本身管不管用 |

第 4 集反过来,写的是检查,所以多几个文件:`checks.rs` 是要写的,`machines.rs` 是拿来检查的引擎,`planted.rs` 是种下的十二个错,`answer.rs` 是答案。`cargo run` 打出一张表,看哪个错被抓住,哪个溜走了。

第 5 集要和别的程序算好的数比:`reference.json` 和小词表 `tiny_tokenizer.json` 都是 `reference.py` 写的。测试不用下载模型;`cargo run` 要给模型文件夹,没给就跳过核对,并且说明白。

第 6 集的测试不看跑得多快,机器忙的时候也能测;`cargo run` 量的才是你这块芯片的速度,量的时候要让 GPU 闲着。

第 7 集的测试也不看速度,用的多半是小整数,要求一位不差。其中三个测试要 macOS 26 以上,系统旧就跳过。

第 8 集写的是 CUDA C++,不走 cargo,走自己的 `run.py`:

```sh
python3 lessons/08/run.py test                       # 测试,在 CPU 上跑,不用显卡
python3 lessons/08/run.py                            # 有英伟达显卡的话,再在显卡上核对,量你的梯子
python3 lessons/08/run.py --features solution        # 换成参考答案,examples/cuda/product.h
```

| 文件 | 内容 |
| --- | --- |
| `product.h` | 起点,五处空着 |
| `stand_in.h` | 假的显卡:在 CPU 上一个线程一个线程地跑,等的时候才换人 |
| `tests.cpp` | 测试 |
| `ladder.cu` | 在真的显卡上核对,再量梯子 |
| `run.py` | 编译,运行 |

第 9 集的测试同样不看速度,也不用模型;`cargo run` 后面加上第 5 集下载的模型文件夹,就用你写的代码把它压成 4 比特,再和它聊天。

第 10 集的测试拿 64 位的定义当答案,也不看速度。第 3、4 处要 macOS 26 以上,系统旧就跳过;`cargo run` 量你的写法比写表快多少,后面加上模型文件夹就用它聊天。

第 11 集的测试也不看速度,不用模型;`cargo run` 先打出你的编译器写的代码,再量并起来快多少,后面加上模型文件夹就用它聊天。

第 12 集的测试不看速度,也不用模型,有几处直接看你的计划,不看答案:少等一次,有时候照样算对。`cargo run` 打出你给一个 token 排的计划,再比一比放录音和每次重新排,后面加上模型文件夹就用它聊天。

第 13 集的起点有两个文件:`mixed.rs` 和 `mixed.metal`,三处空白在内核里。测试不看速度,也不用模型,拿 32 位的写法当答案;`cargo run` 用 FP32、BF16、FP16 各训练同一个小模型 300 步,把检验损失并排打出来。要矩阵单元,也就是 Metal 4。

第 14 集也要和别的程序对:`reference.json` 是 `reference.py` 用 torch 造的一个很小的模型,不用下载什么。`cargo run` 让一个很小的模型背八段文字;后面加上模型文件夹,就教它写藏头诗。

第 15 集的测试连 GPU 都不用:`examples/serve/machine.rs` 是一台没有模型的小机器,谁读错了一块缓存,后面说的就全不同。`cargo run` 数四种排法各要走几趟,后面加上模型文件夹就用你的调度器开一个服务。

第 16 集的 `reference.json` 和 `tiny_tokenizer.json` 也是 `reference.py` 写的,用 transformers 造的一个很小的 ERNIE。`cargo run` 让一个很小的模型从头走到尾:教,压,八个人一起问;后面加上模型文件夹就聊天,两家的模型都行。`TASK.md` 的末尾是两张单子,留给自己往上加的人。

别的集,参考答案就是引擎自己的文件,所以没有另存一份:`diff lessons/02/tape.rs src/tape.rs` 看到的就是答案。

## 给维护的人

```sh
python3 lessons/check.py             # 检查全部作业
python3 lessons/check.py 02          # 只检查第 2 集
python3 lessons/check.py --record 02 # 引擎的训练变了以后,重新记录标准的损失
python3 lessons/check.py --show 04   # 第 4 集:空着、检查太弱、答案,三种情况各打印一遍
python3 lessons/check.py --card 08   # 要英伟达显卡:种下的错,真的显卡能发现几个
```

它检查四件事:起点除了空着的地方,和 `src/` 一字不差;空着的时候每个测试都失败,而且说得出是哪一处没写;参考答案全部通过;`wrong.json` 里的每一种错都会被指定的测试抓住。改了 `src/` 或 `examples/cuda/product.h` 就要跑一遍。

第 5 集的标准答案要重新生成的话,装好 transformers,运行 `python lessons/05/reference.py <模型文件夹>`;第 14、16 集的是各自文件夹里的 `reference.py`。

第 4 集的 `wrong.json` 里放的是写得不够好的检查。`misses` 是这一处会漏掉的错,`slips` 是四处加起来还会溜走的错,多一个少一个都不行。

加一集:建一个文件夹,把要写的文件从 `src/` 抄过来挖空,在 `Cargo.toml` 里加一段 `[[example]]`。要换 GPU 程序,只写那一个 kernel 就行,`kernels.rs` 会按名字替换。第 2 到第 6 集的作业用 `Gpu::with_kernels`,矩阵乘法和注意力还是那几集的写法。
