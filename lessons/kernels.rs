//! Shared by all lessons: put the kernels of a lesson in place of the engine's.

/// The engine's kernels, except that a kernel in `mine` replaces the one of the same name.
pub fn replace(engine: &str, mine: &str) -> String {
    let mut all = engine.to_string();
    for kernel in mine.split("\nkernel void ").skip(1) {
        let name = kernel.split('(').next().unwrap();
        let from = all.find(&format!("\nkernel void {name}(")).expect("the engine has no such kernel");
        let length = all[from..].find("\n}\n").unwrap() + 3;
        all.replace_range(from..from + length, "\n");
    }
    all + mine
}
