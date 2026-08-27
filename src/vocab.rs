use crate::error::{Error, Result};

pub const MAX_PHONEMES: usize = 510;

pub const PAD: i64 = 0;

static TABLE: &[(char, i64)] = &[
    (' ', 16),
    ('!', 5),
    ('"', 11),
    ('$', 0),
    ('(', 12),
    (')', 13),
    (',', 3),
    ('.', 4),
    (':', 2),
    (';', 1),
    ('?', 6),
    ('A', 24),
    ('I', 25),
    ('O', 31),
    ('Q', 33),
    ('S', 35),
    ('T', 36),
    ('W', 39),
    ('Y', 41),
    ('a', 43),
    ('b', 44),
    ('c', 45),
    ('d', 46),
    ('e', 47),
    ('f', 48),
    ('h', 50),
    ('i', 51),
    ('j', 52),
    ('k', 53),
    ('l', 54),
    ('m', 55),
    ('n', 56),
    ('o', 57),
    ('p', 58),
    ('q', 59),
    ('r', 60),
    ('s', 61),
    ('t', 62),
    ('u', 63),
    ('v', 64),
    ('w', 65),
    ('x', 66),
    ('y', 67),
    ('z', 68),
    ('æ', 72),
    ('ç', 78),
    ('ð', 81),
    ('ø', 116),
    ('ŋ', 112),
    ('œ', 120),
    ('ɐ', 70),
    ('ɑ', 69),
    ('ɒ', 71),
    ('ɔ', 76),
    ('ɕ', 77),
    ('ɖ', 80),
    ('ə', 83),
    ('ɚ', 85),
    ('ɛ', 86),
    ('ɜ', 87),
    ('ɟ', 90),
    ('ɡ', 92),
    ('ɣ', 139),
    ('ɤ', 140),
    ('ɥ', 99),
    ('ɨ', 101),
    ('ɪ', 102),
    ('ɯ', 110),
    ('ɰ', 111),
    ('ɲ', 114),
    ('ɳ', 113),
    ('ɴ', 115),
    ('ɸ', 118),
    ('ɹ', 123),
    ('ɻ', 126),
    ('ɽ', 129),
    ('ɾ', 125),
    ('ʁ', 128),
    ('ʂ', 130),
    ('ʃ', 131),
    ('ʈ', 132),
    ('ʊ', 135),
    ('ʋ', 136),
    ('ʌ', 138),
    ('ʎ', 143),
    ('ʒ', 147),
    ('ʔ', 148),
    ('ʝ', 103),
    ('ʣ', 18),
    ('ʤ', 82),
    ('ʥ', 19),
    ('ʦ', 20),
    ('ʧ', 133),
    ('ʨ', 21),
    ('ʰ', 162),
    ('ʲ', 164),
    ('ˈ', 156),
    ('ˌ', 157),
    ('ː', 158),
    ('\u{303}', 17),
    ('β', 75),
    ('θ', 119),
    ('χ', 142),
    ('ᵊ', 42),
    ('ᵝ', 22),
    ('ᵻ', 177),
    ('—', 9),
    ('“', 14),
    ('”', 15),
    ('…', 10),
    ('→', 171),
    ('↓', 169),
    ('↗', 172),
    ('↘', 173),
    ('ꭧ', 23),
];

#[derive(Debug, Clone)]
pub struct Vocab {
    entries: std::borrow::Cow<'static, [(char, i64)]>,
}

impl Default for Vocab {
    fn default() -> Self {
        Self::builtin()
    }
}

impl Vocab {
    pub fn builtin() -> Self {
        Self {
            entries: std::borrow::Cow::Borrowed(TABLE),
        }
    }

    pub fn from_tokenizer_json(text: &str) -> Result<Self> {
        let start = text
            .find("\"vocab\"")
            .ok_or_else(|| Error::InvalidModel("tokenizer.json has no \"vocab\"".into()))?;
        let rest = &text[start + "\"vocab\"".len()..];
        let open = rest
            .find('{')
            .ok_or_else(|| Error::InvalidModel("tokenizer.json vocab is not an object".into()))?;
        let mut chars = rest[open + 1..].chars().peekable();
        let mut entries: Vec<(char, i64)> = Vec::new();
        loop {
            match chars.peek() {
                None => return Err(Error::InvalidModel("tokenizer.json vocab is unterminated".into())),
                Some('}') => break,
                Some(c) if c.is_whitespace() || *c == ',' => {
                    chars.next();
                    continue;
                }
                Some('"') => {}
                Some(c) => {
                    return Err(Error::InvalidModel(format!("tokenizer.json vocab: unexpected {c:?}")));
                }
            }
            chars.next();
            let key = json_string(&mut chars)?;
            skip_ws(&mut chars);
            if chars.next() != Some(':') {
                return Err(Error::InvalidModel("tokenizer.json vocab: expected ':'".into()));
            }
            skip_ws(&mut chars);
            let mut num = String::new();
            while let Some(c) = chars.peek() {
                if c.is_ascii_digit() || *c == '-' {
                    num.push(*c);
                    chars.next();
                } else {
                    break;
                }
            }
            let id: i64 = num
                .parse()
                .map_err(|_| Error::InvalidModel(format!("tokenizer.json vocab: bad id for {key:?}")))?;
            let mut key_chars = key.chars();
            match (key_chars.next(), key_chars.next()) {
                (Some(c), None) => entries.push((c, id)),
                _ => continue,
            }
        }
        if entries.is_empty() {
            return Err(Error::InvalidModel("tokenizer.json vocab is empty".into()));
        }
        entries.sort_unstable_by_key(|(c, _)| *c);
        entries.dedup_by_key(|(c, _)| *c);
        Ok(Self {
            entries: std::borrow::Cow::Owned(entries),
        })
    }

    pub fn id(&self, c: char) -> Option<i64> {
        self.entries
            .binary_search_by_key(&c, |(k, _)| *k)
            .ok()
            .map(|i| self.entries[i].1)
    }

    pub fn len(&self) -> usize {
        self.entries.len()
    }

    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }

    pub fn encode(&self, phonemes: &str) -> Result<Vec<i64>> {
        let body: Vec<i64> = phonemes.chars().filter_map(|c| self.id(c)).collect();
        if body.is_empty() {
            return Err(Error::InvalidInput("no known phonemes in input".into()));
        }
        if body.len() > MAX_PHONEMES {
            return Err(Error::InvalidInput(format!(
                "{} phonemes exceeds the {MAX_PHONEMES} the model accepts",
                body.len()
            )));
        }
        let mut tokens = Vec::with_capacity(body.len() + 2);
        tokens.push(PAD);
        tokens.extend_from_slice(&body);
        tokens.push(PAD);
        Ok(tokens)
    }
}

fn skip_ws(chars: &mut std::iter::Peekable<std::str::Chars<'_>>) {
    while chars.peek().is_some_and(|c| c.is_whitespace()) {
        chars.next();
    }
}

fn json_string(chars: &mut std::iter::Peekable<std::str::Chars<'_>>) -> Result<String> {
    let mut out = String::new();
    while let Some(c) = chars.next() {
        match c {
            '"' => return Ok(out),
            '\\' => {
                let esc = chars.next().ok_or_else(|| Error::InvalidModel("bad escape".into()))?;
                match esc {
                    'n' => out.push('\n'),
                    't' => out.push('\t'),
                    'r' => out.push('\r'),
                    'b' => out.push('\u{8}'),
                    'f' => out.push('\u{c}'),
                    'u' => {
                        let mut hex = String::new();
                        for _ in 0..4 {
                            hex.push(
                                chars
                                    .next()
                                    .ok_or_else(|| Error::InvalidModel("truncated \\u escape".into()))?,
                            );
                        }
                        let unit =
                            u32::from_str_radix(&hex, 16).map_err(|_| Error::InvalidModel(format!("bad \\u{hex}")))?;
                        let ch = if (0xd800..0xdc00).contains(&unit) {
                            let mut low = String::new();
                            if chars.next() != Some('\\') || chars.next() != Some('u') {
                                return Err(Error::InvalidModel("lone high surrogate".into()));
                            }
                            for _ in 0..4 {
                                low.push(
                                    chars
                                        .next()
                                        .ok_or_else(|| Error::InvalidModel("truncated surrogate".into()))?,
                                );
                            }
                            let lo = u32::from_str_radix(&low, 16)
                                .map_err(|_| Error::InvalidModel(format!("bad \\u{low}")))?;
                            char::from_u32(0x10000 + ((unit - 0xd800) << 10) + (lo - 0xdc00))
                        } else {
                            char::from_u32(unit)
                        };
                        out.push(ch.ok_or_else(|| Error::InvalidModel("bad code point".into()))?);
                    }
                    other => out.push(other),
                }
            }
            other => out.push(other),
        }
    }
    Err(Error::InvalidModel("unterminated string".into()))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn builtin_table_is_sorted_and_unique() {
        let v = Vocab::builtin();
        assert_eq!(v.len(), 115);
        for w in TABLE.windows(2) {
            assert!(w[0].0 < w[1].0, "table out of order at {:?}", w[0]);
        }
    }

    #[test]
    fn known_ids_match_the_reference_tokenizer() {
        let v = Vocab::builtin();
        for (c, want) in [
            ('$', 0),
            (';', 1),
            (' ', 16),
            ('A', 24),
            ('O', 31),
            ('a', 43),
            ('z', 68),
            ('ə', 83),
            ('ɹ', 123),
            ('ˈ', 156),
            ('ᵻ', 177),
        ] {
            assert_eq!(v.id(c), Some(want), "{c:?}");
        }
        for c in ['B', 'g', '\u{1}', '\u{10ffff}'] {
            assert_eq!(v.id(c), None, "{c:?}");
        }
    }

    #[test]
    fn encode_pads_and_drops_unknown_characters() {
        let v = Vocab::builtin();
        assert_eq!(v.encode("ɡa").unwrap(), vec![0, 92, 43, 0]);
        assert_eq!(v.encode("ga").unwrap(), vec![0, 43, 0]);
    }

    #[test]
    fn encode_rejects_empty_and_overlong_runs() {
        let v = Vocab::builtin();
        assert!(matches!(v.encode("###"), Err(Error::InvalidInput(_))));
        let long = "a".repeat(MAX_PHONEMES + 1);
        assert!(matches!(v.encode(&long), Err(Error::InvalidInput(_))));
        let ok = "a".repeat(MAX_PHONEMES);
        assert_eq!(v.encode(&ok).unwrap().len(), MAX_PHONEMES + 2);
    }

    #[test]
    fn tokenizer_json_round_trips_through_the_parser() {
        let json = r#"{"model":{"vocab":{"$":0,"a":43,"ə":83,"ab":9}}}"#;
        let v = Vocab::from_tokenizer_json(json).unwrap();
        assert_eq!(v.id('$'), Some(0));
        assert_eq!(v.id('a'), Some(43));
        assert_eq!(v.id('ə'), Some(83));
        assert_eq!(v.len(), 3);
    }

    #[test]
    fn tokenizer_json_rejects_junk() {
        for bad in [r#"{}"#, r#"{"vocab":[]}"#, r#"{"vocab":{"a":}"#, r#"{"vocab":{}}"#] {
            assert!(Vocab::from_tokenizer_json(bad).is_err(), "{bad}");
        }
    }
}
