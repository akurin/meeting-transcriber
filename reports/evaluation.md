# Evaluation report

Generated: 2026-11-30T16:11:15+00:00

Environment: Linux-7.2.12-orbstack-00394-gbecdd6130068-aarch64-with-glibc2.43 · 10 CPUs · CUDA: False · torch 2.15.0+cu132

## ASR

| Fixture | Mode | Duration | WER | CER | RU WER | PL WER | Lang acc | RTF |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| ru_single | adaptive | 7.6s | 0.000 | 0.000 | 0.0 | — | 1.00 | 1.4 |
| pl_single | adaptive | 7.6s | 0.312 | 0.067 | — | 0.3125 | 1.00 | 1.11 |
| ru_pl_alternating | adaptive | 64.3s | 0.024 | 0.013 | 0.0357 | 0.0149 | 1.00 | 1.31 |
| ru_pl_alternating | auto | 64.3s | 0.455 | 0.442 | 0.9643 | 0.0149 | 0.67 | 0.46 |

## Diarization + full pipeline

| Fixture | Speakers | DER | Speaker acc | Start MAE | End MAE | WER | RTF |
|---|---:|---:|---:|---:|---:|---:|---:|
| three_speakers_ru | 3 | 0.216 | 1.00 | 0.717 | 1.173 | 0.073 | 1.21 |
| two_speakers_interrupt | 2 | 0.278 | 1.00 | 0.817 | 0.397 | 0.438 | 1.43 |

## Long recording

- 255.4s audio, 2 chunks, 36 segments, 176.5s elapsed (RTF 0.69)

Metrics are computed against FLEURS reference transcripts. Russian-only accuracy does not prove code-switch handling; the alternating fixture is the important one.
