# kokoro-tts-rs

[Kokoro](https://huggingface.co/hexgrad/Kokoro-82M) text to speech in Rust, through ONNX Runtime and without Python.

It takes the phonemes that [misaki](https://github.com/hexgrad/misaki) makes and gives you 24 kHz audio. Long text is cut at punctuation and joined into one clip.

## Install

```toml
[dependencies]
kokoro-tts-rs = { git = "https://github.com/Servus-Altissimi/kokoro-tts-rs" }
```

The library is called `kokoro`.

## Use

```rust
use std::path::Path;

let tts = kokoro::Kokoro::open(Path::new("kokoro.onnx"))?;
let voice = kokoro::Voice::open(Path::new("af_heart.bin"))?;
let audio = tts.speak("həlˈO, wˈɜɹld!", &voice, 1.0)?;
```

```sh
cargo run --release --example speak -- kokoro.onnx af_heart.bin "həlˈO" out.wav
```

## Model

Get a model from `onnx/` and a voice from `voices/` of [Kokoro-82M-v1.0-ONNX](https://huggingface.co/onnx-community/Kokoro-82M-v1.0-ONNX).

## Features

| Feature | |
|---|---|
| `engine` | ONNX Runtime, on by default. Without it you get the tokeniser and the voice reader |
| `cuda`, `directml`, `coreml`, `nnapi`, `xnnpack` | Run on that accelerator when there is one |
