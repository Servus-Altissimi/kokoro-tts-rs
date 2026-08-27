#![deny(rustdoc::broken_intra_doc_links)]

pub mod error;
pub mod split;
#[cfg(feature = "engine")]
pub mod tts;
pub mod vocab;
pub mod voice;

pub use error::{Error, Result};
pub use split::split_phonemes;
#[cfg(feature = "engine")]
pub use tts::{Kokoro, SAMPLE_RATE};
pub use vocab::{MAX_PHONEMES, Vocab};
pub use voice::{STYLE_DIM, Voice};
