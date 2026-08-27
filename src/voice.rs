use std::path::Path;

use crate::error::{Error, Result};

pub const STYLE_DIM: usize = 256;

pub const STYLE_ROWS: usize = 510;

#[derive(Debug, Clone)]
pub struct Voice {
    name: String,
    rows: Vec<f32>,
}

impl Voice {
    pub fn open(path: &Path) -> Result<Self> {
        if !path.exists() {
            return Err(Error::ModelNotFound(path.to_path_buf()));
        }
        let name = path
            .file_stem()
            .map(|s| s.to_string_lossy().into_owned())
            .unwrap_or_else(|| "voice".to_string());
        Self::from_bytes(&name, &std::fs::read(path)?)
    }

    pub fn from_bytes(name: &str, bytes: &[u8]) -> Result<Self> {
        if !bytes.len().is_multiple_of(STYLE_DIM * 4) {
            return Err(Error::InvalidVoice(format!(
                "{} bytes is not a whole number of {STYLE_DIM}-wide f32 rows",
                bytes.len()
            )));
        }
        let rows_present = bytes.len() / (STYLE_DIM * 4);
        if rows_present == 0 {
            return Err(Error::InvalidVoice("style pack is empty".into()));
        }
        let rows = bytes
            .chunks_exact(4)
            .map(|b| f32::from_le_bytes([b[0], b[1], b[2], b[3]]))
            .collect::<Vec<f32>>();
        if rows.iter().any(|v| !v.is_finite()) {
            return Err(Error::InvalidVoice(format!("{name} contains non-finite values")));
        }
        Ok(Self {
            name: name.to_string(),
            rows,
        })
    }

    pub fn name(&self) -> &str {
        &self.name
    }

    pub fn rows(&self) -> usize {
        self.rows.len() / STYLE_DIM
    }

    pub fn style(&self, phonemes: usize) -> &[f32] {
        let last = self.rows().saturating_sub(1);
        let row = phonemes.saturating_sub(1).min(last);
        &self.rows[row * STYLE_DIM..(row + 1) * STYLE_DIM]
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn pack(rows: usize) -> Vec<u8> {
        (0..rows * STYLE_DIM).flat_map(|i| (i as f32).to_le_bytes()).collect()
    }

    #[test]
    fn reads_a_full_pack() {
        let v = Voice::from_bytes("af_test", &pack(STYLE_ROWS)).unwrap();
        assert_eq!(v.name(), "af_test");
        assert_eq!(v.rows(), STYLE_ROWS);
        assert_eq!(v.style(1)[0], 0.0);
        assert_eq!(v.style(2)[0], STYLE_DIM as f32);
    }

    #[test]
    fn style_lookup_clamps_at_both_ends() {
        let v = Voice::from_bytes("t", &pack(4)).unwrap();
        assert_eq!(v.style(0)[0], 0.0);
        assert_eq!(v.style(4)[0], 3.0 * STYLE_DIM as f32);
        assert_eq!(v.style(9999)[0], 3.0 * STYLE_DIM as f32);
    }

    #[test]
    fn rejects_ragged_empty_and_non_finite_packs() {
        assert!(matches!(
            Voice::from_bytes("t", &[0u8; 300]),
            Err(Error::InvalidVoice(_))
        ));
        assert!(matches!(Voice::from_bytes("t", &[]), Err(Error::InvalidVoice(_))));
        let mut nan = pack(1);
        nan[..4].copy_from_slice(&f32::NAN.to_le_bytes());
        assert!(matches!(Voice::from_bytes("t", &nan), Err(Error::InvalidVoice(_))));
    }
}
