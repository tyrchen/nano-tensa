# 语料来源

- 仓库:<https://github.com/Werneror/Poetry>,文件 `唐.csv`(简体,49,195 首)
- 提交:`4cfe49c06858e00d15f84d192fe5294295f79689`
- 原文件 sha256:`ee090a07b837b68861015b0501bf4ee13c5293b25f540cbab25b4645b839e74c`
- 许可:MIT(见下)。诗本身早已进入公有领域。

`python3 data/prepare.py` 会下载这个文件、核对 sha256,再生成 `train.txt`、`val.txt` 和 `vocab.txt`。清洗分四步:

1. 只留四句或八句、每句都是五个字或都是七个字的诗;标点统一成“，”和“。”。原文用“囗”代替缺字,这样的诗也不要。
2. 去重:一首诗如果有一半或更多的句子已经出现过,就不要。
3. 字表取最常见的 4,093 个字,加上两个标点和一个结束符,共 4,096 个;含有其他字的诗不要。
4. 留出约 5% 用来检验。检验诗与其他任何一首诗都没有相同的句子。

最后得到 28,536 首训练诗、1,475 首检验诗。

## 原仓库的许可

MIT License

Copyright (c) 2018 Werner

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.

# 考试用的新闻

`news_zh.txt` 和 `news_en.txt` 只用来考公开模型(第 9 集),不拿来训练。

- 来源:维基新闻(Wikinews),<https://zh.wikinews.org/> 和 <https://en.wikinews.org/>。
- 许可:知识共享 署名 4.0(CC BY 4.0),<https://creativecommons.org/licenses/by/4.0/>。
- 作者:维基新闻的贡献者。每篇的标题、日期和版本号在 `news.json` 里;在网址后面加 `?oldid=版本号`,就能看到原文和作者的名单。
- 改动:只留正文的段落,去掉标题、图片、表格、脚注和链接,每篇排成一行。

文章都写于 2025 年 6 月以后,而 Qwen3 在 2025 年 4 月发布,所以它训练的时候不可能见过。中文 27 篇,英文 37 篇。中文有简体也有繁体,有几篇写的是同一位旅行家。

`python3 data/news.py` 按版本号重新下载,得到同样的文字;`--list` 重新挑文章。

# 教真模型的例子(第 14 集)

- 藏头诗:每首四句的唐诗,把每句的第一个字取出来当题目,诗就是答案。诗来自上面的 `train.txt` 和 `val.txt`,没有新的来源。题目由程序写,`cargo run --release --example tune -- data` 会重新生成。
- 记账:一句话里的时间、事情、花了多少钱,全部由 `examples/tune/skills.rs` 里的词表拼出来,没有用别人的数据。
- `ordinary.tsv`:40 个常识问题和认可的答案,自己写的,只用来看模型有没有忘事,不拿来训练。
