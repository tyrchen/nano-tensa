# nano-tensa

一台很小但完整的 AI 引擎:既能训练,也能推理。它在 Mac 的 GPU 上从零学写唐诗,全部代码一次就能读完。这是课程《从零写一台 AI 引擎》第一集用的代码。

没有用任何机器学习框架。矩阵乘法、Transformer、反向传播、优化器、KV 缓存都写在这里,依赖只有 Metal 的 Rust 绑定。

## 运行

需要一台 Apple 芯片的 Mac 和最新稳定版 Rust。在仓库目录里运行:

```sh
cargo run --release train                # 从头训练 3000 步
cargo run --release write 春风           # 接着“春风”写一首诗
cargo run --release write 春风 0.8 1     # 指定温度和种子,每次结果一样
cargo run --release bench                # 测矩阵乘法的速度
cargo run --release --example teach      # 让它单独练一首《静夜思》,看它几步背会
cargo run --release --example line       # 猜一条直线、量误差、往回推:让程序自己越猜越准
cargo run --release --example count      # 不用跑模型,先数清每种计算要做几次、搬多少字节
cargo run --release --example check      # 张量、步长、自动求导,再种六个错,看哪种检查能抓住
cargo test --release                     # 检查每一步算得对不对
```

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

在 M5 Pro(20 核 GPU)上,训练一次用了 4 到 5 分钟。别的机器没有测过。

## 从哪里读起

| 文件 | 讲什么 |
| --- | --- |
| `src/kernels.metal` | GPU 上的全部计算,第一个就是矩阵乘法:一个线程算一格 |
| `src/gpu.rs` | 显存,以及怎样把计算交给 GPU |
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

模型有 421 万个参数:4 层,4 个头,宽 256,一次最多看 64 个字,字表 4,096 个字。

## 它能做到什么

训练前,它写出来的是乱码。训练后,它知道一句五个字或七个字、写四句或八句,也会用唐诗里常见的词。但它不懂自己在写什么:单看一句往往像诗,连起来经常不通,押韵也不稳定。

训练时的样例、损失曲线和一次计算的完整数字都在 `film/` 里,说明见 `film/notes.md`。

## 数据

诗来自 [Werneror/Poetry](https://github.com/Werneror/Poetry)(MIT 许可),清洗后有 28,536 首用来训练,1,475 首用来检验。来源、清洗办法和许可见 `data/SOURCE.md`。

## 许可

代码用 [MIT 许可](LICENSE)。
