# Model dependencies, licenses and attribution

The application code is MIT-licensed (see `../LICENSE`). Models are downloaded
at runtime; they are not bundled. Review each license before redistributing a
machine that has cached the models.

| Dependency | Used for | License | Link |
|---|---|---|---|
| OpenAI Whisper large-v3-turbo weights | Speech recognition | MIT | https://huggingface.co/openai/whisper-large-v3-turbo |
| faster-whisper | CTranslate2 Whisper implementation | MIT | https://github.com/SYSTRAN/faster-whisper |
| mlx-whisper | Apple Silicon/Metal Whisper backend (optional) | MIT | https://pypi.org/project/mlx-whisper/ |
| MLX | Apple Silicon array/ML framework | MIT | https://github.com/ml-explore/mlx |
| CTranslate2 | Efficient inference runtime | MIT | https://github.com/OpenNMT/CTranslate2 |
| pyannote.audio | Diarization framework | MIT | https://github.com/pyannote/pyannote-audio |
| pyannote/speaker-diarization-3.1 | Gated end-to-end diarization | MIT (gated access) | https://huggingface.co/pyannote/speaker-diarization-3.1 |
| pyannote/segmentation-3.0 | Gated segmentation model | MIT (gated access) | https://huggingface.co/pyannote/segmentation-3.0 |
| pyannote/wespeaker-voxceleb-resnet34-LM | Ungated speaker embeddings | **CC-BY-4.0** | https://huggingface.co/pyannote/wespeaker-voxceleb-resnet34-LM |
| Silero VAD | Voice activity detection | MIT | https://github.com/snakers4/silero-vad |
| PyTorch / torchaudio | Tensor runtime | BSD-style | https://pytorch.org |
| Streamlit | Web interface | Apache-2.0 | https://streamlit.io |
| python-docx | DOCX export | MIT | https://github.com/python-openxml/python-docx |
| FFmpeg | Audio extraction | LGPL-2.1+ / GPL depending on build | https://ffmpeg.org/legal.html |
| Google FLEURS | Test fixtures only | CC-BY-4.0 | https://huggingface.co/datasets/google/fleurs |

## Gated pyannote access

`pyannote/speaker-diarization-3.1` and `pyannote/segmentation-3.0` require you to
accept the model conditions on Hugging Face and use an access token. The app
does not bypass this. If you do not want an account, use the ungated embedding
engine, which relies on `pyannote/wespeaker-voxceleb-resnet34-LM`.

## CC-BY-4.0 attribution

The `pyannote/wespeaker-voxceleb-resnet34-LM` model is licensed under Creative
Commons Attribution 4.0. If you publish outputs or redistribute a bundle that
includes this model, include attribution to its authors (pyannoteAI / WeSpeaker
contributors) and a link to the model card above. The test fixtures built from
Google FLEURS are also CC-BY-4.0; they are generated locally and should not be
redistributed without attribution.

## FFmpeg

FFmpeg is invoked as an external executable. Your distribution’s FFmpeg build may
be LGPL or GPL depending on compiled codecs. This project does not link FFmpeg
into the Python process; comply with the license of the build you install.
