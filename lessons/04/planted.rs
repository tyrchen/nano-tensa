//! The twelve planted mistakes, and how a check is tried on them. The first six are those of
//! film/check.json, the others those of film/planted.json.

use crate::checks;
use crate::graph::Bug;
use crate::machines::{Calculator, Engine, Library, OnGpu, Slip};
use nano_tensa::gpu::Gpu;
use std::panic::{AssertUnwindSafe, catch_unwind};

pub const BLANKS: [&str; 4] =
    ["乘法,和慢答案比", "坡度,和挪一挪量出来的比", "一个字一个字读,和一口气读比", "单独读,和两段一起读比"];

pub enum What {
    Calculating(Bug),
    Reading(Slip),
}

pub struct Mistake {
    pub name: &'static str,
    pub what: What,
    /// The blanks whose check should notice it.
    pub caught_by: &'static [usize],
    pub hint: &'static str,
}

impl Mistake {
    /// Blanks 1 and 2 judge calculating, blanks 3 and 4 judge reading.
    pub fn concerns(&self, blank: usize) -> bool {
        matches!(self.what, What::Calculating(_)) == (blank <= 2)
    }
}

const fn calculating(
    name: &'static str,
    bug: Bug,
    caught_by: &'static [usize],
    hint: &'static str,
) -> Mistake {
    Mistake { name, what: What::Calculating(bug), caught_by, hint }
}

const fn reading(name: &'static str, slip: Slip, caught_by: &'static [usize], hint: &'static str) -> Mistake {
    Mistake { name, what: What::Reading(slip), caught_by, hint }
}

pub const MISTAKES: [Mistake; 12] = [
    calculating(
        "用了两次,坡度只留后一份",
        Bug::Overwrite,
        &[2],
        "往前算的结果全对,只有倒着传回来的坡度错了。你查过坡度吗?",
    ),
    calculating(
        "转置忘了换步长",
        Bug::WrongStride,
        &[1, 2],
        "它往前算错,倒着走也跟着错,两边正好配得上。你的标准答案,是不是它自己给的?另外,对称的矩阵转不转都一样。",
    ),
    calculating(
        "乘法倒着算,忘了转置",
        Bug::ForgottenTranspose,
        &[2],
        "往前算的结果全对,只有坡度错了。如果 W 是对称的,坡度也看不出来。",
    ),
    calculating(
        "一行加到很多行,坡度只收一份",
        Bug::OneCopy,
        &[2],
        "b 只有一行,却加到了 x 的每一行上。如果 x 也只有一行呢?",
    ),
    calculating(
        "relu 倒着走,全都放行",
        Bug::NoMask,
        &[2],
        "小于 0 的数,坡度到它那里应该停住。你的输入算到 relu 的时候,有小于 0 的吗?",
    ),
    calculating(
        "平均值倒着走,忘了除以个数",
        Bug::NoDivision,
        &[2],
        "坡度的方向全对,只是大了很多倍。你查过坡度的大小吗?",
    ),
    reading(
        "新字的位置不往前走",
        Slip::PlaceStuck,
        &[3],
        "一口气读的那几个字全对,后面单独读的每一个字都错。你比到后面了吗?",
    ),
    reading(
        "新字的遮挡不往前走",
        Slip::MaskStuck,
        &[3],
        "一口气读的那几个字全对,后面单独读的字只看得见第一个字。你比到后面了吗?",
    ),
    reading(
        "新写的字没有存进缓存",
        Slip::NotStored,
        &[3],
        "后面单独读的第一个字还是对的,从第二个起才错。你比了每一步,还是只比了一步?",
    ),
    reading(
        "开头的最后一个字读了两遍",
        Slip::ReadTwice,
        &[3],
        "从开头的最后一个字起就错了。你拿来对照的那一份,是不是也用同一种读法读的?",
    ),
    reading(
        "忘了遮挡",
        Slip::MaskForgotten,
        &[3],
        "一口气读的时候,前面的字偷看了后面的字。一个字一个字读,后面还没有字,偷看不到。这个错在诗里看不出来。",
    ),
    reading(
        "两段文字的缓存拿反了",
        Slip::Swapped,
        &[4],
        "只读一段,它不会出错。两段一模一样,或者太短,也看不出来:它读到一半才拿反。",
    ),
];

#[derive(PartialEq)]
pub enum Verdict {
    Passes,
    Complains(String),
    /// The blank is still a `todo!`.
    Empty,
}

fn verdict(check: impl FnOnce()) -> Verdict {
    let Err(why) = catch_unwind(AssertUnwindSafe(check)) else { return Verdict::Passes };
    let words = why.downcast_ref::<String>().cloned();
    let words = words.or(why.downcast_ref::<&str>().map(|s| s.to_string())).unwrap_or_default();
    if words.starts_with("not yet implemented") { Verdict::Empty } else { Verdict::Complains(words) }
}

fn calculate(blank: usize, machine: &dyn Calculator) {
    if blank == 1 { checks::check_product(machine) } else { checks::check_slopes(machine) }
}

fn read(blank: usize, engine: &Engine) {
    if blank == 3 { checks::check_cache(engine) } else { checks::check_neighbours(engine) }
}

/// Without a mistake: the tensor library and the engine for calculating, the engine for reading.
pub fn on_sound(blank: usize) -> Verdict {
    verdict(|| {
        if blank <= 2 {
            calculate(blank, &Library(Bug::None));
            calculate(blank, &OnGpu(Gpu::new()));
        } else {
            read(blank, &Engine::new(Slip::None));
        }
    })
}

pub fn on_mistake(blank: usize, mistake: &Mistake) -> Verdict {
    verdict(|| match mistake.what {
        What::Calculating(bug) => calculate(blank, &Library(bug)),
        What::Reading(slip) => read(blank, &Engine::new(slip)),
    })
}
