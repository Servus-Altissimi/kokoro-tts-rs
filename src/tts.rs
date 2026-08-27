use std::path::Path;
use std::sync::Mutex;

use ort::session::{RunOptions, Session, builder::GraphOptimizationLevel};
use ort::value::Tensor;

use crate::error::{Error, Result};
use crate::split::split_phonemes;
use crate::vocab::Vocab;
use crate::voice::{STYLE_DIM, Voice};

pub const SAMPLE_RATE: u32 = 24_000;

const LEAD_S: f32 = 0.05;

const QUIET: f32 = 0.003;

const NUDGES: [f32; 5] = [1.0, 1.01, 0.99, 1.02, 0.98];

pub struct Kokoro {
    session: Mutex<Session>,
    vocab: Vocab,
}

impl Kokoro {
    pub fn open(path: &Path) -> Result<Self> {
        Self::open_with_vocab(path, Vocab::builtin())
    }

    #[allow(clippy::vec_init_then_push)]
    pub fn open_with_vocab(path: &Path, vocab: Vocab) -> Result<Self> {
        if !path.exists() {
            return Err(Error::ModelNotFound(path.to_path_buf()));
        }
        let threads = std::thread::available_parallelism().map(|n| n.get()).unwrap_or(4);
        #[cfg(feature = "xnnpack")]
        let session_threads = 1;
        #[cfg(not(feature = "xnnpack"))]
        let session_threads = threads;
        let mut builder = Session::builder()
            .map_err(Error::onnx("kokoro"))?
            .with_optimization_level(GraphOptimizationLevel::Level3)
            .map_err(Error::onnx("kokoro"))?
            .with_memory_pattern(false)
            .map_err(Error::onnx("kokoro"))?
            .with_intra_threads(session_threads)
            .map_err(Error::onnx("kokoro"))?;
        #[cfg(feature = "xnnpack")]
        {
            builder = builder.with_intra_op_spinning(false).map_err(Error::onnx("kokoro"))?;
        }
        #[cfg(not(feature = "xnnpack"))]
        let _ = threads;
        #[cfg(any(
            feature = "cuda",
            feature = "directml",
            feature = "coreml",
            feature = "nnapi",
            feature = "xnnpack"
        ))]
        {
            use ort::ep;
            let mut eps = Vec::new();
            #[cfg(feature = "cuda")]
            eps.push(ep::CUDA::default().build());
            #[cfg(feature = "directml")]
            eps.push(ep::DirectML::default().build());
            #[cfg(feature = "coreml")]
            eps.push(ep::CoreML::default().build());
            #[cfg(feature = "nnapi")]
            eps.push(ep::NNAPI::default().build());
            #[cfg(feature = "xnnpack")]
            eps.push(
                ep::XNNPACK::default()
                    .with_intra_op_num_threads(
                        std::num::NonZeroUsize::new(threads).unwrap_or(std::num::NonZeroUsize::MIN),
                    )
                    .build(),
            );
            builder = builder.with_execution_providers(eps).map_err(Error::onnx("kokoro"))?;
        }
        let session = builder.commit_from_file(path).map_err(Error::onnx("kokoro"))?;
        Ok(Self {
            session: Mutex::new(session),
            vocab,
        })
    }

    pub fn vocab(&self) -> &Vocab {
        &self.vocab
    }

    pub fn speak(&self, phonemes: &str, voice: &Voice, speed: f32) -> Result<Vec<f32>> {
        self.speak_with(phonemes, voice, speed, &mut |_, _| true)
    }

    pub fn speak_with(
        &self,
        phonemes: &str,
        voice: &Voice,
        speed: f32,
        progress: &mut dyn FnMut(usize, usize) -> bool,
    ) -> Result<Vec<f32>> {
        let chunks = split_phonemes(phonemes);
        if chunks.is_empty() {
            return Err(Error::InvalidInput("no known phonemes in input".into()));
        }
        join_chunks(&chunks, progress, |chunk| self.speak_chunk(chunk, voice, speed))
    }

    pub fn speak_chunk(&self, phonemes: &str, voice: &Voice, speed: f32) -> Result<Vec<f32>> {
        if !(speed.is_finite() && speed > 0.0) {
            return Err(Error::InvalidInput(format!(
                "speed {speed} must be finite and positive"
            )));
        }
        let tokens = self.vocab.encode(phonemes)?;
        let style = voice.style(tokens.len() - 2);
        if style.len() != STYLE_DIM {
            return Err(Error::InvalidVoice(format!(
                "{} has {}-wide rows, the model takes {STYLE_DIM}",
                voice.name(),
                style.len()
            )));
        }

        let mut last = None;
        for nudge in NUDGES {
            let data = self.run(&tokens, style, speed * nudge)?;
            if data.iter().all(|s| s.is_finite()) {
                return Ok(data);
            }
            last = Some(data.len());
        }
        Err(Error::InvalidModel(format!(
            "kokoro produced non-finite audio ({} samples) at every retry",
            last.unwrap_or(0)
        )))
    }

    fn run(&self, tokens: &[i64], style: &[f32], speed: f32) -> Result<Vec<f32>> {
        let mut guard = self.session.lock().map_err(|_| Error::Onnx {
            stage: "kokoro",
            message: "session mutex poisoned".into(),
        })?;
        let (shape, data) = (|| -> ort::Result<_> {
            let mut opts = RunOptions::new()?;
            opts.set("memory.enable_memory_arena_shrinkage", "cpu:0")?;
            let n = tokens.len() as i64;
            let inputs = ort::inputs![
                "input_ids" => Tensor::from_array(([1_i64, n], tokens.to_vec()))?,
                "style" => Tensor::from_array(([1_i64, STYLE_DIM as i64], style.to_vec()))?,
                "speed" => Tensor::from_array(([1_i64], vec![speed]))?,
            ];
            let outputs = guard.run_with_options(inputs, &opts)?;
            let (shape, data) = outputs["waveform"].try_extract_tensor::<f32>()?;
            Ok((shape.to_vec(), data.to_vec()))
        })()
        .map_err(Error::onnx("kokoro"))?;

        if data.is_empty() {
            return Err(Error::InvalidModel(format!(
                "kokoro produced shape {shape:?}, no samples"
            )));
        }
        Ok(data)
    }
}

fn join_chunks(
    chunks: &[String],
    progress: &mut dyn FnMut(usize, usize) -> bool,
    mut speak: impl FnMut(&str) -> Result<Vec<f32>>,
) -> Result<Vec<f32>> {
    let mut out = Vec::new();
    for (i, chunk) in chunks.iter().enumerate() {
        if !progress(i, chunks.len()) {
            return Err(Error::Cancelled);
        }
        let piece = speak(chunk)?;
        let from = if i == 0 { 0 } else { lead_in(&piece) };
        out.extend_from_slice(&piece[from..]);
    }
    Ok(out)
}

fn lead_in(piece: &[f32]) -> usize {
    let peak = piece.iter().fold(0.0_f32, |m, s| m.max(s.abs()));
    let first = piece.iter().position(|s| s.abs() > peak * QUIET).unwrap_or(0);
    first.saturating_sub((LEAD_S * SAMPLE_RATE as f32) as usize)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn chunks(n: usize) -> Vec<String> {
        (0..n).map(|i| format!("chunk{i}")).collect()
    }

    #[test]
    fn every_chunk_is_reported_and_joined_in_order() {
        let mut seen = Vec::new();
        let out = join_chunks(
            &chunks(3),
            &mut |done, total| {
                seen.push((done, total));
                true
            },
            |chunk| Ok(vec![chunk.len() as f32]),
        )
        .unwrap();
        assert_eq!(seen, vec![(0, 3), (1, 3), (2, 3)]);
        assert_eq!(out, vec![6.0, 6.0, 6.0]);
    }

    #[test]
    fn later_pieces_lose_their_lead_in_but_not_their_sound() {
        let lead = (LEAD_S * SAMPLE_RATE as f32) as usize;
        let piece = |silence: usize| {
            let mut p = vec![0.0; silence];
            p.extend([0.5, -0.5, 0.25]);
            p
        };
        let out = join_chunks(&chunks(2), &mut |_, _| true, |c| {
            Ok(piece(if c == "chunk0" { 9000 } else { 6000 }))
        })
        .unwrap();
        assert_eq!(out.len(), 9003 + lead + 3);
        assert_eq!(&out[out.len() - 3..], &[0.5, -0.5, 0.25]);
        assert_eq!(lead_in(&[0.5, 0.0]), 0);
        assert_eq!(lead_in(&[0.0; 50]), 0);
    }

    #[test]
    fn stopping_leaves_no_half_clip() {
        let mut calls = 0;
        let err = join_chunks(
            &chunks(4),
            &mut |_, _| {
                calls += 1;
                calls < 3
            },
            |_| Ok(vec![1.0]),
        )
        .unwrap_err();
        assert!(matches!(err, Error::Cancelled), "{err}");
        assert_eq!(err.to_string(), "cancelled");
        assert_eq!(calls, 3);
    }

    #[test]
    fn stopping_before_the_first_chunk_costs_no_model_call() {
        let mut spoken = 0;
        let err = join_chunks(&chunks(2), &mut |_, _| false, |_| {
            spoken += 1;
            Ok(vec![1.0])
        })
        .unwrap_err();
        assert!(matches!(err, Error::Cancelled), "{err}");
        assert_eq!(spoken, 0);
    }
}
