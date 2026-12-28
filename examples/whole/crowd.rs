//! The first join: many people, served from recordings. The same 48 visitors as in episode 15, once with every pass
//! worked out anew and once played, and everybody must hear the same. Counted, not timed.

use crate::check;
use crate::visitors::{Visitor, visitors};
use crate::{Result, family, save};
use nano_tensa::attention::FEW;
use nano_tensa::crowd::Engine;
use nano_tensa::gpu::Gpu;
use nano_tensa::model::Model;
use nano_tensa::serve::{Piece, Settings};
use nano_tensa::words::Words;
use std::collections::HashSet;

pub const SETTINGS: Settings =
    Settings { people: 16, rows: 128, guesses: 0, keep: true, together: false, ends: vec![] };

/// Let everybody come at their time. Returns the answers and the passes.
fn serve(engine: &mut Engine, visitors: &[Visitor]) -> (Vec<Vec<u32>>, Vec<Vec<Piece>>) {
    let (mut answers, mut passes) = (vec![vec![]; visitors.len()], vec![]);
    let mut left = visitors.iter().peekable();
    for now in 0.. {
        while let Some(visitor) = left.next_if(|visitor| visitor.at <= now) {
            engine.scheduler.join(visitor.request.clone()).unwrap();
        }
        if engine.scheduler.is_empty() && left.peek().is_none() {
            break;
        }
        let pass = engine.scheduler.plan();
        for news in engine.compute(&pass) {
            answers[news.id as usize - 1].extend(news.tokens);
        }
        if !pass.is_empty() {
            passes.push(pass);
        }
    }
    (answers, passes)
}

/// How many recordings would it take if the lists of blocks were filled up to a multiple of this?
fn shapes(passes: &[Vec<Piece>], lists: usize) -> usize {
    let short = |pass: &&Vec<Piece>| pass.iter().all(|piece| piece.tokens.len() <= 4 * FEW);
    let shape = |pass: &Vec<Piece>| {
        let sum = |of: fn(&Piece) -> usize| pass.iter().map(of).sum::<usize>();
        [sum(|p| p.tokens.len()), sum(|p| p.blocks.len()).next_multiple_of(lists), sum(|p| p.wanted)]
    };
    passes.iter().filter(short).map(shape).collect::<HashSet<_>>().len()
}

pub fn crowd(folders: &[&str]) -> Result<()> {
    let mut rows = vec![];
    for folder in folders {
        let gpu = Gpu::new();
        let visitors = visitors(&Words::open(&format!("{folder}/tokenizer.json"))?);
        let model = Model::open(&gpu, folder)?;
        for guesses in [0, 4] {
            let settings = Settings { guesses, ..SETTINGS };
            let mut anew = Engine::new(&gpu, &model, settings.clone(), 128);
            anew.passes = None;
            let (right, _) = serve(&mut anew, &visitors);
            drop(anew);
            gpu.tidy();
            let mut engine = Engine::new(&gpu, &model, settings, 128);
            let before = gpu.sent.get();
            let (answers, passes) = serve(&mut engine, &visitors);
            let commands = gpu.sent.get() - before;
            let same = answers.iter().zip(&right).filter(|(a, b)| a == b).count();
            assert_eq!(same, visitors.len(), "somebody hears something else");
            let recorded = engine.passes.as_ref().unwrap();
            let (made, played, bytes) = (recorded.recorded, recorded.played, recorded.bytes());
            let tokens: usize = answers.iter().map(Vec::len).sum();
            let (family, four) = (family(folder)?, model.four());
            println!(
                "{family},{},猜 {guesses} 个:{} 趟,录 {made} 趟,放 {played} 趟,别的 {} 趟;录音占 {:.1} MB;{same} / {} 个人听到的一字不差,{tokens} 个 token",
                if four { "4 比特" } else { "FP32" },
                passes.len(),
                passes.len() - made - played,
                bytes as f64 / 1e6,
                visitors.len()
            );
            let lists: Vec<String> =
                [1, 16, 64, 256].map(|lists| format!("\"{lists}\":{}", shapes(&passes, lists))).into();
            println!("  单子补到 1、16、64、256 的倍数,要录几种:{lists:?}");
            rows.push(format!(
                "{{\"model_type\":{family:?},\"four_bits\":{four},\"guesses\":{guesses},\"visitors\":{},\"same_answer\":{same},\"tokens\":{tokens},\"passes\":{},\"recorded\":{made},\"played\":{played},\"recording_bytes\":{bytes},\"commands\":{commands},\"shapes_if_lists_are_filled_up_to\":{{{}}}}}",
                visitors.len(),
                passes.len(),
                lists.join(",")
            ));
        }
    }
    save(
        "film/whole-crowd.json",
        &format!("\"people_at_a_time\":{},\"rows\":[\n{}\n]", SETTINGS.people, rows.join(",\n")),
    )
}

/// Episode 15 has compared the crowd with everybody alone on its own model. The same check for models that came later.
pub fn alone(folders: &[&str]) -> Result<()> {
    let mut rows = vec![];
    for folder in folders {
        let gpu = Gpu::new();
        let visitors = visitors(&Words::open(&format!("{folder}/tokenizer.json"))?);
        let model = Model::open(&gpu, folder)?;
        let weights = if model.four() { "4 bits" } else { "FP32" };
        let family = family(folder)?;
        println!("{family}");
        let row = check::check(&gpu, &model, weights, &visitors);
        rows.push(format!("{{\"model_type\":{family:?},\"checked\":{row}}}"));
    }
    save("film/whole-alone.json", &format!("\"rows\":[\n{}\n]", rows.join(",\n")))
}
