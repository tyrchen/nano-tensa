//! The command line: train, write, bench, limits, chat, four.

use nano_tensa::data::{Rng, Vocab};
use nano_tensa::gpu::Gpu;
use nano_tensa::model::Model;
use nano_tensa::train::TEMPERATURE;
use nano_tensa::words::Words;
use nano_tensa::{bench, chat, four, limits, train, write};
use std::error::Error;
use std::io::{Write, stdout};
use std::time::{SystemTime, UNIX_EPOCH};

const HELP: &str = "用法:
  nano-tensa train [步数]                  从头训练,模型存到 out/model.bin
  nano-tensa write [开头] [温度] [种子]    接着开头写一首诗
  nano-tensa bench                         测矩阵乘法的速度
  nano-tensa limits [模型文件夹]           这块芯片上最快能跑多快,离它还有多远
  nano-tensa chat <模型文件夹> [种子]      和一个公开模型聊天
  nano-tensa four <模型文件夹> <新文件夹>  把一个公开模型的权重压成 4 比特,之后一样能聊";

fn main() -> Result<(), Box<dyn Error>> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let arg = |i: usize| args.get(i).map(String::as_str);
    match arg(0) {
        Some("train") => train::train(&Gpu::new(), arg(1).unwrap_or("3000").parse()?, "out")?,
        Some("write") => {
            let now = SystemTime::now().duration_since(UNIX_EPOCH)?.as_secs();
            let temperature = arg(2).map_or(Ok(TEMPERATURE), str::parse)?;
            let seed = arg(3).map_or(Ok(now), str::parse)?;
            write_one(arg(1).unwrap_or(""), temperature, seed)?;
        }
        Some("chat") => {
            let (gpu, folder) = (Gpu::new(), arg(1).ok_or(HELP)?);
            let words = Words::open(&format!("{folder}/tokenizer.json"))?;
            let model = Model::open(&gpu, folder)?;
            chat::chat(&gpu, &words, &model, arg(2).map_or(Ok(1), str::parse)?)?;
        }
        Some("four") => four::convert(arg(1).ok_or(HELP)?, arg(2).ok_or(HELP)?)?,
        Some("bench") => bench::bench(&Gpu::new()),
        Some("limits") => limits::limits(&Gpu::new(), arg(1))?,
        _ => println!("{HELP}"),
    }
    Ok(())
}

fn write_one(opening: &str, temperature: f32, seed: u64) -> Result<(), Box<dyn Error>> {
    let (gpu, vocab) = (Gpu::new(), Vocab::load());
    let model =
        Model::load(&gpu, "out/model.bin").map_err(|e| format!("out/model.bin: {e}(先运行 train)"))?;
    let show = |text: String| {
        print!("{}", text.replace('。', "。\n"));
        stdout().flush().unwrap();
    };
    let ids = vocab.encode(opening)?;
    show(opening.to_string());
    write::write_poem(&gpu, &model, &ids, temperature, &mut Rng(seed), |id| show(vocab.decode(&[id])));
    Ok(())
}
