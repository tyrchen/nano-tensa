//! 48 people with a question, always the same ones, at the same times: a list to compare ways of serving with. It is made
//! up by a random number generator with a fixed seed. Nobody has recorded real traffic, and the notes must not say so.

use nano_tensa::chat::page;
use nano_tensa::data::Rng;
use nano_tensa::serve::Request;
use nano_tensa::words::Words;

pub struct Visitor {
    /// When they come: the number of a pass, for counting; for the clock, every such step is a fixed time.
    pub at: usize,
    pub kind: &'static str,
    pub request: Request,
}

const COUNT: usize = 48;
/// On average, one more visitor after so many passes.
const APART: f32 = 4.0;

const SHORT: [&str; 12] = [
    "天为什么是蓝的?",
    "「床前明月光」的下一句是什么?",
    "给我讲一个关于猫的小故事。",
    "What is the capital of France?",
    "用一句话解释什么是矩阵乘法。",
    "写一首关于秋天的五言诗。",
    "Explain what a cache is to a child.",
    "一斤铁和一斤棉花,哪个重?",
    "推荐三本中国古典小说,各说一句理由。",
    "怎么煮一碗好吃的面条?",
    "Write a haiku about the sea.",
    "把「今天天气很好」翻译成英语。",
];

/// The beginning that a quarter of the visitors share: the rules of a shop, about 400 tokens.
pub const RULES: &str = "你是一家网上书店的客服。请遵守下面的规则。\n\
1. 只回答和本店有关的问题:找书、下单、付款、发货、退货、发票。别的问题,礼貌地说明你帮不上忙。\n\
2. 回答要短,一般不超过三句话。先说结论,再说原因。\n\
3. 下单以后两小时内可以自己取消,超过两小时要联系人工客服。\n\
4. 每天下午四点以前付款的订单当天发出,四点以后的第二天发出。周日和法定节假日不发货。\n\
5. 满九十九元免运费,不满的收八元。新疆、西藏、内蒙古另加十元。\n\
6. 收到书七天内可以退货,书要干净,没有写过字。退回的运费由买家出;发错了书或者书有破损,运费由本店出。\n\
7. 电子书、已经拆封的光盘和特价书不能退。\n\
8. 发票默认是电子发票,付款后二十四小时内发到邮箱。要纸质发票,请在下单时写明抬头和税号。\n\
9. 找书的时候,先问清楚书名和作者。本店没有的书,可以登记,到货后短信通知。\n\
10. 不要承诺规则里没有写的优惠,也不要透露别的顾客的信息。\n\
11. 顾客生气的时候,先道歉,再说怎么解决。不要和顾客争论。\n\
12. 不知道答案,就说不知道,请顾客打电话找人工客服,早上九点到晚上九点有人接。";

pub const SHOP: [&str; 6] = [
    "我昨天下的单,怎么还没发货?",
    "书的封面破了,能退吗?",
    "你们有《红楼梦》吗?",
    "买了八十块钱的书,运费多少?",
    "发票什么时候能收到?",
    "今天天气怎么样?",
];

pub fn visitors(words: &Words) -> Vec<Visitor> {
    let news = std::fs::read_to_string("data/news_zh.txt").unwrap();
    let news: Vec<char> = news.chars().collect();
    let mut rng = Rng(15);
    let mut time = 0.0;
    let mut one = |i: usize| {
        // The gaps between visitors who know nothing of each other.
        time += -APART * (1.0 - rng.uniform()).ln();
        let mut below = |n: usize| (rng.uniform() * n as f32) as usize % n;
        let user = |text: String| ("user", text);
        let (kind, turns) = match below(4) {
            0 => {
                let (from, count) = (below(news.len() - 1500), 200 + below(1000));
                let text: String = news[from..from + count].iter().collect();
                ("news", vec![user(format!("{text}\n\n用一句话概括上面这段新闻。"))])
            }
            1 => ("shop", vec![("system", RULES.to_string()), user(SHOP[below(SHOP.len())].to_string())]),
            _ => ("short", vec![user(SHORT[below(SHORT.len())].to_string())]),
        };
        // Most answers are short, a few are long: 16 to about 300 tokens.
        let room = 16 + (-80.0 * (1.0 - rng.uniform()).ln()).min(284.0) as usize;
        let request = Request { text: page(words, &turns, false), room, temperature: 0.0, seed: i as u64 };
        Visitor { at: time as usize, kind, request }
    };
    (0..COUNT).map(&mut one).collect()
}

pub fn json(visitors: &[Visitor]) -> String {
    let row = |v: &Visitor| {
        let (question, answer) = (v.request.text.len(), v.request.room);
        format!(
            "{{\"at\":{},\"kind\":{:?},\"question_tokens\":{question},\"answer_tokens\":{answer}}}",
            v.at, v.kind
        )
    };
    visitors.iter().map(row).collect::<Vec<_>>().join(",\n")
}
