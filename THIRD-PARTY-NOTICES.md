# Third-party components

Video Studio includes these open-source components. Each keeps its own licence.

| Component | Files | Licence | Source |
|---|---|---|---|
| Kokoro-82M text-to-speech model and voices (hexgrad) | `hqz-*.txt` (gzip-compressed ONNX model, stored as base64 text), `voice-*.txt` | Apache-2.0 | https://huggingface.co/hexgrad/Kokoro-82M |
| kokoro-onnx model export (thewh1teagle) | ONNX export of the model above | MIT | https://github.com/thewh1teagle/kokoro-onnx |
| ONNX Runtime Web (Microsoft) | `ort*.mjs`, `ortwasm.txt` (gzip-compressed WebAssembly, stored as base64 text) | MIT | https://github.com/microsoft/onnxruntime |
| phonemizer.js (Xenova) | `phonemizer.js` | Apache-2.0 | https://github.com/xenova/phonemizer.js |
| eSpeak NG, compiled into phonemizer.js | `phonemizer.js` | GPL-3.0-or-later | https://github.com/espeak-ng/espeak-ng |
| Google Fonts (Manrope, Montserrat, Poppins, Bebas Neue, Oswald, Archivo Black, Space Grotesk, Playfair Display, DM Serif Display, Caveat) | Loaded from fonts.googleapis.com | SIL Open Font License 1.1 | https://fonts.google.com |

"Team voice (blend)" (`voice-team_blend2.txt`) is a weighted mix of the Kokoro voices Lily, Sky and Bella.

The eSpeak NG source code is available at the link above, as the GPL requires.

## mp4-muxer 5.2.2
Built into index.html to write MP4 files. MIT License, Copyright (c) 2023 Vanilagy. https://github.com/Vanilagy/mp4-muxer

## Speech model for auto captions (asr-*)
Zipformer transducer trained on GigaSpeech, from k2-fsa/sherpa-onnx (https://github.com/k2-fsa/sherpa-onnx), Apache License 2.0. Stored gzip-compressed and split into parts.

## Background removal model (seg-u2netp.bin)
U2-Net (u2netp) by Xuebin Qin et al. (https://github.com/xuebinqin/U-2-Net), Apache License 2.0, as distributed by danielgatis/rembg (MIT).
