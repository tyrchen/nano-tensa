//! Just enough JSON for the files in film/.

/// Six significant digits; a number that is no number becomes null.
pub fn num(x: f64) -> String {
    if !x.is_finite() {
        return "null".to_string();
    }
    let short: f64 = format!("{x:.5e}").parse().unwrap();
    format!("{short:?}")
}

pub fn list(numbers: impl IntoIterator<Item = f64>) -> String {
    format!("[{}]", numbers.into_iter().map(num).collect::<Vec<_>>().join(","))
}

/// One item per line.
pub fn lines(items: &[String]) -> String {
    format!("[\n{}\n]", items.join(",\n"))
}
