use std::path::Path;
use std::time::Instant;

fn main() -> kokoro::Result<()> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let (model, voice_path, phonemes, out, speed) = match args.as_slice() {
        [m, v, p] => (m.clone(), v.clone(), p.clone(), "out.wav".to_string(), 1.0),
        [m, v, p, o] => (m.clone(), v.clone(), p.clone(), o.clone(), 1.0),
        [m, v, p, o, s] => (m.clone(), v.clone(), p.clone(), o.clone(), s.parse().unwrap_or(1.0)),
        _ => {
            eprintln!("usage: speak <model.onnx> <voice.bin> <phonemes> [out.wav] [speed]");
            std::process::exit(2);
        }
    };

    let t0 = Instant::now();
    let tts = kokoro::Kokoro::open(Path::new(&model))?;
    let voice = kokoro::Voice::open(Path::new(&voice_path))?;
    let loaded = t0.elapsed();

    let t1 = Instant::now();
    let audio = tts.speak(&phonemes, &voice, speed)?;
    let spoke = t1.elapsed();

    let spec = hound::WavSpec {
        channels: 1,
        sample_rate: kokoro::SAMPLE_RATE,
        bits_per_sample: 16,
        sample_format: hound::SampleFormat::Int,
    };
    let mut w = hound::WavWriter::create(&out, spec).expect("create wav");
    for s in &audio {
        w.write_sample((s.clamp(-1.0, 1.0) * i16::MAX as f32) as i16)
            .expect("write sample");
    }
    w.finalize().expect("finalize wav");

    let seconds = audio.len() as f32 / kokoro::SAMPLE_RATE as f32;
    let peak = audio.iter().fold(0.0_f32, |a, s| a.max(s.abs()));
    println!("{out}: {seconds:.2}s, peak {peak:.3}");
    eprintln!(
        "load {loaded:.2?}, speak {spoke:.2?} ({:.1}x realtime)",
        seconds / spoke.as_secs_f32()
    );
    Ok(())
}
