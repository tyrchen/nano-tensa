//! What can we teach? Every skill makes its own questions with a seed, and a program can tell right from wrong.
//! Nothing here needs a model.

use nano_tensa::data::Rng;
use std::collections::HashSet;

/// One question. `answer` is what we teach; `key` is what the checker needs to know.
#[derive(Clone, Debug)]
pub struct Task {
    pub question: String,
    pub answer: String,
    pub key: String,
}

/// Training, choosing and final. The choosing set picks the checkpoint; the final set is asked once.
pub struct Split {
    pub train: Vec<Task>,
    pub choose: Vec<Task>,
    pub last: Vec<Task>,
    /// Questions whose answers are known to be good, only to measure the loss: from the choosing side.
    pub held: Vec<Task>,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Skill {
    /// Four lines whose first characters are given.
    Poem,
    /// A sentence about money becomes a line for a table.
    Ledger,
    /// The name of a year in the cycle of sixty. Only looked at, not taught.
    Year,
}

pub const SEED: u64 = 14;

impl Skill {
    pub fn name(self) -> &'static str {
        match self {
            Skill::Poem => "poem",
            Skill::Ledger => "ledger",
            Skill::Year => "year",
        }
    }

    pub fn split(self) -> Split {
        match self {
            Skill::Poem => poems(),
            Skill::Ledger => ledger(),
            Skill::Year => years(),
        }
    }

    /// Is the whole answer right, and nothing else in it?
    pub fn right(self, task: &Task, answer: &str) -> bool {
        match self {
            Skill::Poem => poem_is_right(&task.key, &lines(answer)),
            Skill::Ledger | Skill::Year => {
                let plain = |text: &str| text.chars().filter(|c| !c.is_whitespace()).collect::<String>();
                plain(answer) == plain(&task.key)
            }
        }
    }

    /// Is a right answer somewhere in it? For a model that likes to say more than was asked.
    pub fn somewhere(self, task: &Task, answer: &str) -> bool {
        match self {
            Skill::Poem => lines(answer).windows(4).any(|four| poem_is_right(&task.key, four)),
            Skill::Ledger | Skill::Year => {
                let plain = |text: &str| text.chars().filter(|c| !c.is_whitespace()).collect::<String>();
                plain(answer).contains(&plain(&task.key))
            }
        }
    }
}

// ---------- a poem with a hidden message ----------

/// Cut at punctuation and line breaks. Marks that only decorate, such as ** or 「」, do not count.
pub fn lines(text: &str) -> Vec<String> {
    let cut = |c: char| "，。？！；：、,.?!;:\n".contains(c);
    let decoration = |c: &char| !c.is_whitespace() && !"*#\"“”‘’「」『』《》()（）-—>·".contains(*c);
    text.split(cut)
        .map(|line| line.chars().filter(decoration).collect::<String>())
        .filter(|line| !line.is_empty())
        .collect()
}

/// `key` is the width of a line and the four first characters, such as "5春风又绿".
fn poem_is_right(key: &str, lines: &[String]) -> bool {
    let mut key = key.chars();
    let width = key.next().and_then(|c| c.to_digit(10)).expect("a width") as usize;
    let heads: Vec<char> = key.collect();
    let chinese = |c: char| ('\u{4e00}'..='\u{9fff}').contains(&c);
    lines.len() == 4
        && lines.iter().zip(&heads).all(|(line, &head)| {
            line.chars().count() == width && line.chars().all(chinese) && line.starts_with(head)
        })
}

pub fn heads(poem: &str) -> String {
    lines(poem).iter().filter_map(|line| line.chars().next()).collect()
}

/// The question of the film, and three other ways to say the same, which are never in the training set.
pub fn ask_for_poem(width: usize, heads: &str, way: usize) -> String {
    let spaced: Vec<String> = heads.chars().map(String::from).collect();
    let [five, listed] = [if width == 5 { "五" } else { "七" }.to_string(), spaced.join("、")];
    match way {
        0 => format!("写一首藏头诗，四句，每句{five}个字，每句的第一个字依次是：{listed}。"),
        1 => format!("请用“{heads}”四个字藏头，写一首{five}言绝句。"),
        2 => format!("帮我作首诗好吗？要四句，一句{five}个字，每句开头的字连起来是“{heads}”。"),
        _ => format!("{five}言藏头诗：{heads}"),
    }
}

fn poem_task(poem: &str) -> Task {
    let (heads, width) = (heads(poem), lines(poem)[0].chars().count());
    Task {
        question: ask_for_poem(width, &heads, 0),
        answer: poem.to_string(),
        key: format!("{width}{heads}"),
    }
}

/// The poems of four lines in a file of data/.
fn short_poems(path: &str) -> Vec<String> {
    let path = format!("{}/data/{path}", env!("CARGO_MANIFEST_DIR"));
    let text = std::fs::read_to_string(&path).unwrap_or_else(|e| panic!("{path}: {e}"));
    text.lines().filter(|poem| lines(poem).len() == 4).map(String::from).collect()
}

/// Four first characters that no poem has: each comes from another poem.
fn new_heads(rng: &mut Rng, poems: &[&String], known: &mut HashSet<String>) -> String {
    loop {
        let nth = |line: usize, rng: &mut Rng| {
            let poem = poems[(rng.next_u64() % poems.len() as u64) as usize];
            heads(poem).chars().nth(line).unwrap()
        };
        let mixed: String = (0..4).map(|line| nth(line, rng)).collect();
        if mixed.chars().collect::<HashSet<_>>().len() == 4 && known.insert(mixed.clone()) {
            return mixed;
        }
    }
}

fn poems() -> Split {
    let mut rng = Rng(SEED);
    let width = |poem: &String| lines(poem)[0].chars().count();
    let mut take = |path: &str, count: usize| {
        let mut poems = short_poems(path);
        rng.shuffle(&mut poems);
        let mut some = vec![];
        for wanted in [5, 7] {
            some.push(
                poems.iter().filter(|poem| width(poem) == wanted).take(count).cloned().collect::<Vec<_>>(),
            );
        }
        some
    };
    // As many poems of five as of seven characters a line.
    let train = take("train.txt", 2700).concat();
    let held = take("val.txt", 100);
    // The held out poems again: one half for choosing, one half for the end.
    let half =
        |from: usize| held.iter().flat_map(|poems| poems[from..from + 50].iter()).collect::<Vec<&String>>();
    let (choosing, last) = (half(0), half(50));
    let mut known: HashSet<String> =
        train.iter().chain(held.iter().flatten()).map(|poem| heads(poem)).collect();
    let mut rng = Rng(SEED + 1);
    let mut questions = |from: &[&String], count: usize| -> Vec<Task> {
        let one = |n: usize| {
            let (width, heads) = (5 + n % 2 * 2, new_heads(&mut rng, from, &mut known));
            Task {
                question: ask_for_poem(width, &heads, 0),
                answer: String::new(),
                key: format!("{width}{heads}"),
            }
        };
        (0..count).map(one).collect()
    };
    Split {
        train: train.iter().map(|poem| poem_task(poem)).collect(),
        choose: questions(&choosing, 60),
        last: questions(&last, 200),
        held: choosing.iter().map(|poem| poem_task(poem)).collect(),
    }
}

// ---------- keeping accounts ----------

/// Kinds of spending, and what one says. The last three of a row are kept for the end, the two before for choosing.
const SPENDING: [(&str, [&str; 13]); 6] = [
    (
        "餐饮",
        [
            "吃牛肉面",
            "喝咖啡",
            "吃火锅",
            "点外卖",
            "买早点",
            "吃烤鸭",
            "喝奶茶",
            "吃饺子",
            "吃麻辣烫",
            "吃寿司",
            "吃小龙虾",
            "喝豆浆",
            "吃披萨",
        ],
    ),
    (
        "交通",
        [
            "打车去机场",
            "坐地铁",
            "给车加油",
            "买高铁票",
            "坐公交",
            "停车",
            "骑共享单车",
            "坐出租车回家",
            "过高速",
            "坐轮渡",
            "买机票",
            "坐长途汽车",
            "租车",
        ],
    ),
    (
        "购物",
        [
            "买了双袜子",
            "买了把雨伞",
            "买洗发水",
            "买了件衬衫",
            "买纸巾",
            "买了个杯子",
            "买了条毛巾",
            "买了双运动鞋",
            "买牙膏",
            "买了台灯",
            "买了条围巾",
            "买了个背包",
            "买洗衣液",
        ],
    ),
    (
        "娱乐",
        [
            "看电影",
            "唱歌",
            "打羽毛球",
            "看话剧",
            "玩桌游",
            "去游乐园",
            "看演唱会",
            "打台球",
            "逛动物园",
            "看展览",
            "滑雪",
            "听音乐会",
            "打保龄球",
        ],
    ),
    (
        "医疗",
        [
            "买感冒药",
            "看牙",
            "挂号",
            "做体检",
            "买创可贴",
            "拍片子",
            "配眼镜",
            "买维生素",
            "打疫苗",
            "买止咳糖浆",
            "洗牙",
            "买眼药水",
            "验血",
        ],
    ),
    (
        "居家",
        [
            "交电费",
            "交水费",
            "交房租",
            "修水管",
            "换灯泡",
            "交燃气费",
            "请人保洁",
            "交物业费",
            "通下水道",
            "交暖气费",
            "交网费",
            "换门锁",
            "修空调",
        ],
    ),
];
const DAYS: [&str; 6] = ["今天", "昨天", "前天", "周一", "上周六", "大前天"];
const WITH: [&str; 7] = ["", "和老王", "跟同事", "一个人", "陪爸妈", "和朋友", "带孩子"];

/// 0 to 9,999 as people say it: 230 is 两百三, 1200 is 一千二, 208 is 两百零八.
pub fn say(n: usize) -> String {
    let digit = |d: usize| "零一二三四五六七八九".chars().nth(d).unwrap();
    let lead = |d: usize| if d == 2 { '两' } else { digit(d) };
    match n {
        0..=9 => digit(n).to_string(),
        10..=19 => format!("十{}", if n == 10 { String::new() } else { say(n - 10) }),
        20..=99 => {
            format!("{}十{}", digit(n / 10), if n.is_multiple_of(10) { String::new() } else { say(n % 10) })
        }
        _ => {
            let (unit, name) = if n < 1000 { (100, '百') } else { (1000, '千') };
            let rest = n % unit;
            let tail = match rest {
                0 => String::new(),
                _ if rest < unit / 10 => format!("零{}", say(rest)),
                _ if rest.is_multiple_of(unit / 10) => digit(rest / (unit / 10)).to_string(),
                10..=19 => format!("一{}", say(rest)),
                _ => say(rest),
            };
            format!("{}{name}{tail}", lead(n / unit))
        }
    }
}

/// An amount in tenths of a yuan, in one of the ways people write it.
fn amount(tenths: usize, way: u64) -> String {
    let (yuan, jiao) = (tenths / 10, tenths % 10);
    match (way % 3, yuan, jiao) {
        (0, _, 0) => format!("{yuan}块"),
        (0, _, _) => format!("{yuan}.{jiao}元"),
        (_, 0, _) => format!("{}毛", say(jiao).replace('二', "两")),
        (_, 2, 0) => "两块".to_string(),
        (_, _, 0) => format!("{}块", say(yuan)),
        (_, 2, _) => format!("两块{}", say(jiao)),
        _ => format!("{}块{}", say(yuan), say(jiao)),
    }
}

fn ledger() -> Split {
    let mut rng = Rng(SEED + 2);
    let mut known = HashSet::new();
    let mut make = |count: usize, things: std::ops::Range<usize>| -> Vec<Task> {
        let mut tasks = vec![];
        while tasks.len() < count {
            let mut pick = |n: usize| (rng.next_u64() % n as u64) as usize;
            let (kind, all) = SPENDING[pick(SPENDING.len())];
            let (day, with) = (DAYS[pick(DAYS.len())], WITH[pick(WITH.len())]);
            let thing = all[things.start + pick(things.len())];
            // Small amounts more often than large ones, and every third with tenths.
            let yuan = [pick(20), pick(100), pick(1000), pick(10_000)][pick(4)];
            let tenths = yuan * 10 + if pick(3) == 0 { 1 + pick(9) } else { 0 };
            if tenths == 0 || !known.insert((thing, tenths)) {
                continue;
            }
            let sentence = format!("{day}{with}{thing}，花了{}。", amount(tenths, pick(3) as u64));
            let key = format!("{day}|{kind}|{}.{}0", tenths / 10, tenths % 10);
            tasks.push(Task { question: format!("记一笔：{sentence}"), answer: key.clone(), key });
        }
        tasks
    };
    let (train, held, choose, last) =
        (make(3000, 0..8), make(100, 8..10), make(60, 8..10), make(200, 10..13));
    Split { train, choose, last, held }
}

// ---------- the names of the years ----------

fn years() -> Split {
    let task = |year: usize| {
        let nth = |all: &str, n: usize| all.chars().nth(n).unwrap();
        // The year 4 was the first of a cycle.
        let key = format!(
            "{}{}年，属{}",
            nth("甲乙丙丁戊己庚辛壬癸", (year - 4) % 10),
            nth("子丑寅卯辰巳午未申酉戌亥", (year - 4) % 12),
            nth("鼠牛虎兔龙蛇马羊猴鸡狗猪", (year - 4) % 12)
        );
        let question = format!("公元{year}年是什么年？照这个样子回答：甲子年，属鼠");
        Task { question, answer: key.clone(), key }
    };
    let mut years: Vec<usize> = (1000..2100).collect();
    Rng(SEED + 3).shuffle(&mut years);
    let mut take =
        |count: usize| years.split_off(years.len() - count).into_iter().map(task).collect::<Vec<_>>();
    Split { last: take(200), choose: take(60), held: take(100), train: take(700) }
}

// ---------- does anything leak? ----------

/// What two sets have in common: whole questions, four first characters or keys, and whole lines of an answer.
#[derive(Debug, Default, PartialEq)]
pub struct Leaks {
    pub questions: usize,
    pub keys: usize,
    pub lines: usize,
}

pub fn leaks(taught: &[Task], asked: &[Task]) -> Leaks {
    let set = |of: &dyn Fn(&Task) -> Vec<String>| taught.iter().flat_map(of).collect::<HashSet<String>>();
    let shared = |of: &dyn Fn(&Task) -> Vec<String>| {
        let known = set(of);
        asked.iter().filter(|task| of(task).iter().any(|x| known.contains(x))).count()
    };
    let is_poem = |task: &Task| task.key.starts_with(|c: char| c.is_ascii_digit());
    Leaks {
        questions: shared(&|task| vec![task.question.clone()]),
        // Two different sentences may well cost the same on the same day; four first characters are all of a question.
        keys: shared(&|task| if is_poem(task) { vec![task.key[1..].to_string()] } else { vec![] }),
        lines: shared(&|task| if is_poem(task) { lines(&task.answer) } else { vec![] }),
    }
}

/// Lines that stand in a poem of the training set, and all lines.
pub fn copied(train: &[Task], answers: &[String]) -> (usize, usize) {
    let known: HashSet<String> = train.iter().flat_map(|task| lines(&task.answer)).collect();
    let all: Vec<String> = answers.iter().flat_map(|answer| lines(answer)).collect();
    (all.iter().filter(|line| known.contains(*line)).count(), all.len())
}

/// Between which limits is the true share, if `right` of `all` were right? Wilson's interval, 95 percent.
pub fn interval(right: usize, all: usize) -> [f64; 2] {
    let (n, share, z) = (all as f64, right as f64 / all as f64, 1.96f64);
    let middle = (share + z * z / (2.0 * n)) / (1.0 + z * z / n);
    let half = z / (1.0 + z * z / n) * (share * (1.0 - share) / n + z * z / (4.0 * n * n)).sqrt();
    [middle - half, middle + half].map(|x| x.clamp(0.0, 1.0))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn numbers_as_people_say_them() {
        for (n, said) in [
            (2, "二"),
            (10, "十"),
            (12, "十二"),
            (20, "二十"),
            (45, "四十五"),
            (100, "一百"),
            (108, "一百零八"),
            (112, "一百一十二"),
            (150, "一百五"),
            (230, "两百三"),
            (235, "两百三十五"),
            (1000, "一千"),
            (1200, "一千二"),
            (1005, "一千零五"),
            (1050, "一千零五十"),
            (2222, "两千两百二十二"),
        ] {
            assert_eq!(say(n), said);
        }
        assert_eq!(
            [amount(8, 1), amount(325, 1), amount(325, 0), amount(20, 2)],
            ["八毛", "三十二块五", "32.5元", "两块"]
        );
    }

    #[test]
    fn the_checker_of_poems() {
        let task = Task { question: String::new(), answer: String::new(), key: "5春风又绿".into() };
        let good = "春眠不觉晓，风来花自开。又见江南岸，绿柳拂楼台。";
        assert!(Skill::Poem.right(&task, good));
        assert!(Skill::Poem.right(&task, &good.replace('，', "，\n")));
        for bad in [
            &good.replace("春眠", "秋眠"),
            &good.replace("花自开", "花开"),
            &good.replace("，绿柳拂楼台", ""),
            &format!("好的：{good}"),
            &good.replace('晓', "a"),
        ] {
            assert!(!Skill::Poem.right(&task, bad), "{bad}");
        }
        assert!(Skill::Poem.somewhere(&task, &format!("《春》\n{good}\n希望你喜欢！")));
    }

    #[test]
    fn nothing_leaks_and_every_answer_is_right() {
        for skill in [Skill::Poem, Skill::Ledger, Skill::Year] {
            let Split { train, choose, last, held } = skill.split();
            println!(
                "{skill:?}: {} {} {} {}; {:?}",
                train.len(),
                held.len(),
                choose.len(),
                last.len(),
                last[0]
            );
            assert!(train.iter().chain(&held).all(|task| skill.right(task, &task.answer)));
            for (a, b) in
                [(&train, &choose), (&train, &last), (&train, &held), (&choose, &last), (&held, &last)]
            {
                assert_eq!(leaks(a, b), Leaks::default(), "{skill:?}");
            }
            // The check itself must see a leak.
            let mut spoiled = train.clone();
            spoiled.push(last[7].clone());
            assert_eq!(leaks(&spoiled, &last).questions, 1);
        }
    }

    #[test]
    fn the_interval() {
        let [low, high] = interval(8, 10);
        assert!((low - 0.490).abs() < 1e-3 && (high - 0.943).abs() < 1e-3);
    }
}
