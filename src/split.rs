use crate::vocab::MAX_PHONEMES;

const SENTENCE: &[char] = &['.', '!', '?', '…'];

const CLAUSE: &[char] = &[',', ';', ':', '—'];

pub fn split_phonemes(phonemes: &str) -> Vec<String> {
    phonemes.lines().flat_map(|line| split_at(line, MAX_PHONEMES)).collect()
}

fn split_at(phonemes: &str, limit: usize) -> Vec<String> {
    let trimmed = phonemes.trim();
    if trimmed.is_empty() || limit == 0 {
        return Vec::new();
    }
    let mut out = Vec::new();
    let mut rest: &str = trimmed;
    while !rest.is_empty() {
        let chars: Vec<(usize, char)> = rest.char_indices().collect();
        if chars.len() <= limit {
            out.push(rest.to_string());
            break;
        }
        let end = chars[limit].0;
        let head = &rest[..end];
        let cut = break_point(head, SENTENCE)
            .or_else(|| break_point(head, CLAUSE))
            .or_else(|| head.rfind(' ').map(|i| i + 1))
            .unwrap_or(end);
        let (piece, tail) = rest.split_at(cut);
        let piece = piece.trim();
        if !piece.is_empty() {
            out.push(piece.to_string());
        }
        rest = tail.trim_start();
    }
    out
}

fn break_point(head: &str, marks: &[char]) -> Option<usize> {
    head.char_indices()
        .rfind(|(_, c)| marks.contains(c))
        .map(|(i, c)| i + c.len_utf8())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn short_input_is_one_piece() {
        assert_eq!(split_phonemes("həlˈO"), vec!["həlˈO".to_string()]);
        assert_eq!(split_phonemes("  pad  "), vec!["pad".to_string()]);
    }

    #[test]
    fn empty_input_yields_nothing() {
        assert!(split_phonemes("").is_empty());
        assert!(split_phonemes("   \n ").is_empty());
    }

    #[test]
    fn prefers_a_sentence_end_over_a_clause_or_a_space() {
        assert_eq!(split_at("ab. cd, ef gh", 10), vec!["ab.", "cd, ef gh"]);
        assert_eq!(split_at("ab cd, ef gh", 10), vec!["ab cd,", "ef gh"]);
        assert_eq!(split_at("ab cd ef ghij", 10), vec!["ab cd ef", "ghij"]);
    }

    #[test]
    fn falls_back_to_a_hard_cut_and_stays_within_the_limit() {
        let long = "a".repeat(25);
        let pieces = split_at(&long, 10);
        assert_eq!(pieces, vec!["aaaaaaaaaa", "aaaaaaaaaa", "aaaaa"]);
        for p in pieces {
            assert!(p.chars().count() <= 10);
        }
    }

    #[test]
    fn every_piece_fits_the_real_limit() {
        let text = "həlˈO wˈɜɹld. ".repeat(200);
        let pieces = split_phonemes(&text);
        assert!(pieces.len() > 1);
        for p in &pieces {
            assert!(p.chars().count() <= MAX_PHONEMES, "{} chars", p.chars().count());
            assert!(!p.trim().is_empty());
        }
        let rejoined: String = pieces.join(" ");
        let strip = |s: &str| s.chars().filter(|c| !c.is_whitespace()).collect::<String>();
        assert_eq!(strip(&rejoined), strip(&text));
    }

    #[test]
    fn every_line_is_its_own_piece() {
        assert_eq!(
            split_phonemes("ʃˈɑpɪŋ lˈɪst\nmˈɪlk\r\n\n  bɹˈɛd "),
            vec!["ʃˈɑpɪŋ lˈɪst", "mˈɪlk", "bɹˈɛd"]
        );
    }

    #[test]
    fn multibyte_cuts_land_on_character_boundaries() {
        let text = "ˈɜɹ".repeat(400);
        for p in split_phonemes(&text) {
            assert!(p.chars().count() <= MAX_PHONEMES);
        }
    }
}
