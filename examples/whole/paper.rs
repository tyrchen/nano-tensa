//! The new kernel before anybody has measured it: how much it does in a step of teaching, and the least time that
//! takes. It only reads and writes, so the memory is its ceiling.

use crate::learn::poems;
use crate::{Result, save};
use nano_tensa::dice::Dice;
use nano_tensa::fuse::Fuse;
use nano_tensa::gpu::Gpu;
use nano_tensa::json::Json;
use nano_tensa::model::Model;
use nano_tensa::small;
use nano_tensa::tune::{Example, gather_some};
use nano_tensa::words::Words;

pub fn drop(folder: &str) -> Result<()> {
    let limits = Json::parse(&std::fs::read_to_string("film/count.json")?)?;
    let speed = limits["limits"]["gigabytes_per_second"].number().unwrap();
    let words = Words::open(&format!("{folder}/tokenizer.json"))?;
    let [lessons, _] = poems(&words);
    let some: Vec<&Example> = lessons[..8].iter().collect();
    let gpu = Gpu::new();
    let mut model = Model::open(&gpu, folder)?;
    small::attach(&gpu, &mut model, &small::PLACES, small::RANK, small::SCALE, 14);
    let mut places = 0;
    for few in some.chunks(4) {
        places += few.len() * few.iter().map(|x| x.tokens.len() - 1).max().unwrap();
    }
    let dropped = places * model.config.dim * model.config.layers * small::PLACES.len();
    let mut rows = vec![];
    println!("一步八首,{places} 个位置。丢的是 q 和 v 旁边那一份的输入:{dropped} 个数,往前一次,往回一次");
    for (how, fuse) in [("one by one", Fuse::Off), ("fused", Fuse::Best)] {
        gpu.fuse.set(fuse);
        let mut commands = [0; 2];
        for (n, dice) in [None, Some(Dice { keep: 0.9, seed: 1 })].into_iter().enumerate() {
            let before = gpu.sent.get();
            let found = gather_some(&gpu, &model, &some, 4, dice);
            gpu.wait();
            commands[n] = gpu.sent.get() - before;
            std::mem::drop(found);
        }
        let mut names: Vec<String> =
            gpu.shelf().iter().map(|(shape, _)| shape.name()).filter(|name| name.contains("drop")).collect();
        names.sort();
        println!("{how}:不丢 {} 条命令,丢 {} 条;带 drop 的内核 {names:?}", commands[0], commands[1]);
        rows.push(format!(
            "{{\"how\":{how:?},\"commands_without\":{},\"commands_with\":{},\"fused_kernels_with_drop\":{names:?}}}",
            commands[0], commands[1]
        ));
    }
    // Alone it reads 4 bytes and writes 4 for every number, once forward and once back.
    let (alone, joined) = (dropped * 16, dropped * 8);
    let ms = |bytes: usize| bytes as f64 / speed / 1e6;
    println!(
        "上限:单独做要搬 {:.3} GB,至少 {:.3} 毫秒;输入不用再读的时候 {:.3} GB,{:.3} 毫秒",
        alone as f64 / 1e9,
        ms(alone),
        joined as f64 / 1e9,
        ms(joined)
    );
    save(
        "film/whole-drop.json",
        &format!(
            "\"model\":\"Qwen/Qwen3-0.6B\",\"places\":{places},\"numbers_each_way\":{dropped},\"gigabytes_per_second\":{speed},\"bytes_alone\":{alone},\"least_ms_alone\":{:.4},\"bytes_if_nothing_is_read_twice\":{joined},\"least_ms_if_nothing_is_read_twice\":{:.4},\"rows\":[\n{}\n]",
            ms(alone),
            ms(joined),
            rows.join(",\n")
        ),
    )
}
