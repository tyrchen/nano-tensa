//! Just enough JSON to read a model's settings, its table of tokens and its list of weights.

use std::collections::HashMap;
use std::ops::Index;

#[derive(Debug, PartialEq)]
pub enum Json {
    Null,
    Bool(bool),
    Number(f64),
    Text(String),
    List(Vec<Json>),
    Object(HashMap<String, Json>),
}

impl Json {
    pub fn parse(text: &str) -> Result<Json, String> {
        let mut reader = Reader { text, at: 0 };
        let value = reader.value()?;
        reader.space();
        if reader.at == text.len() { Ok(value) } else { Err(reader.wrong("the end")) }
    }

    pub fn number(&self) -> Option<f64> {
        if let Json::Number(n) = self { Some(*n) } else { None }
    }

    pub fn text(&self) -> Option<&str> {
        if let Json::Text(s) = self { Some(s) } else { None }
    }

    pub fn list(&self) -> &[Json] {
        if let Json::List(items) = self { items } else { &[] }
    }

    pub fn object(&self) -> Option<&HashMap<String, Json>> {
        if let Json::Object(fields) = self { Some(fields) } else { None }
    }
}

/// `json["name"]` is Null when there is no such field.
impl Index<&str> for Json {
    type Output = Json;
    fn index(&self, name: &str) -> &Json {
        self.object().and_then(|fields| fields.get(name)).unwrap_or(&Json::Null)
    }
}

struct Reader<'a> {
    text: &'a str,
    at: usize,
}

impl Reader<'_> {
    fn wrong(&self, expected: &str) -> String {
        format!("JSON: expected {expected} at byte {}", self.at)
    }

    fn space(&mut self) {
        let rest = &self.text[self.at..];
        self.at += rest.len() - rest.trim_start_matches([' ', '\t', '\r', '\n']).len();
    }

    /// Skip spaces, then step over `word` if it comes next.
    fn next(&mut self, word: &str) -> bool {
        self.space();
        let found = self.text[self.at..].starts_with(word);
        self.at += if found { word.len() } else { 0 };
        found
    }

    fn need(&mut self, word: &str) -> Result<(), String> {
        if self.next(word) { Ok(()) } else { Err(self.wrong(word)) }
    }

    fn value(&mut self) -> Result<Json, String> {
        for (word, value) in [("null", Json::Null), ("true", Json::Bool(true)), ("false", Json::Bool(false))]
        {
            if self.next(word) {
                return Ok(value);
            }
        }
        if self.next("\"") {
            return self.string().map(Json::Text);
        }
        if self.next("[") {
            let mut items = vec![];
            while !self.next("]") {
                if !items.is_empty() {
                    self.need(",")?;
                }
                items.push(self.value()?);
            }
            return Ok(Json::List(items));
        }
        if self.next("{") {
            let mut fields = HashMap::new();
            while !self.next("}") {
                if !fields.is_empty() {
                    self.need(",")?;
                }
                self.need("\"")?;
                let name = self.string()?;
                self.need(":")?;
                fields.insert(name, self.value()?);
            }
            return Ok(Json::Object(fields));
        }
        let rest = &self.text[self.at..];
        let end = rest.find(|c: char| !c.is_ascii_alphanumeric() && !"+-.".contains(c)).unwrap_or(rest.len());
        let number = rest[..end].parse().map_err(|_| self.wrong("a value"))?;
        self.at += end;
        Ok(Json::Number(number))
    }

    /// The rest of a string whose opening quote has been read.
    fn string(&mut self) -> Result<String, String> {
        let mut out = String::new();
        loop {
            let rest = &self.text[self.at..];
            let plain = rest.find(['"', '\\']).ok_or_else(|| self.wrong("a closing quote"))?;
            out.push_str(&rest[..plain]);
            self.at += plain + 1;
            if rest[plain..].starts_with('"') {
                return Ok(out);
            }
            let escape = rest[plain + 1..].chars().next().ok_or_else(|| self.wrong("an escape"))?;
            self.at += escape.len_utf8();
            out.push(match escape {
                'n' => '\n',
                't' => '\t',
                'r' => '\r',
                'b' => '\u{8}',
                'f' => '\u{c}',
                'u' => self.unicode()?,
                other => other,
            });
        }
    }

    /// Four hex digits; characters beyond 65,535 are written as two such halves.
    fn unicode(&mut self) -> Result<char, String> {
        let mut half = || {
            let digits = self.text.get(self.at..self.at + 4).unwrap_or("");
            self.at += digits.len();
            u32::from_str_radix(digits, 16).map_err(|_| self.wrong("four hex digits"))
        };
        let mut code = half()?;
        if (0xD800..0xDC00).contains(&code) && self.text[self.at..].starts_with("\\u") {
            self.at += 2;
            let digits = self.text.get(self.at..self.at + 4).unwrap_or("");
            let low = u32::from_str_radix(digits, 16).map_err(|_| self.wrong("four hex digits"))?;
            self.at += 4;
            code = 0x10000 + ((code - 0xD800) << 10) + (low.wrapping_sub(0xDC00) & 0x3FF);
        }
        char::from_u32(code).ok_or_else(|| self.wrong("a character"))
    }
}
