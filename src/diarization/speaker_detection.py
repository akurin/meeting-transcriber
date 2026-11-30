"""Speaker diarization.

Primary path: the official pyannote end-to-end pipeline when a Hugging Face
token is available (the pyannote models are gated).  The always-available local
path uses pyannote's ungated WeSpeaker embedding model + Silero VAD + constrained
agglomerative clustering.  Both return stable ``SPEAKER_01..03`` identifiers,
assigned by first speaking time, so IDs never change between chunks.

Diarization identifies *voices*, not people.  ``SPEAKER_01`` is not a name; the
UI lets the user map it to a participant after listening to the audio.
"""

from __future__ import annotations

import logging
import math
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable

import numpy as np

from src.config import Settings, resolve_device
from src.diarization.vad import SpeechInterval, detect_speech
from src.errors import DiarizationError
from src.models import DiarizationResult, DiarizationTurn

logger = logging.getLogger(__name__)

ProgressCallback = Callable[[float, str], None]


def _stable_speaker_ids(turns: list[DiarizationTurn], limit: int | None = None) -> list[DiarizationTurn]:
    ordered: list[str] = []
    for turn in sorted(turns, key=lambda t: (t.start, t.end)):
        if turn.speaker_id not in ordered:
            ordered.append(turn.speaker_id)
    if limit is not None and len(ordered) > limit:
        ordered = ordered[:limit]
    mapping = {
        label: f"SPEAKER_{index + 1:02d}" for index, label in enumerate(ordered)
    }
    for turn in turns:
        turn.speaker_id = mapping.get(turn.speaker_id, turn.speaker_id)
    return turns


def _merge_adjacent(turns: list[DiarizationTurn], max_gap: float = 0.08) -> list[DiarizationTurn]:
    if not turns:
        return []
    turns = sorted(turns, key=lambda t: (t.start, t.end))
    merged = [turns[0]]
    for turn in turns[1:]:
        last = merged[-1]
        if turn.speaker_id == last.speaker_id and turn.start - last.end <= max_gap:
            last.end = max(last.end, turn.end)
            last.overlap = last.overlap or turn.overlap
            last.speaker_candidates = sorted(
                set(last.speaker_candidates) | set(turn.speaker_candidates)
            )
        else:
            merged.append(turn)
    return merged


def _mark_overlaps(turns: list[DiarizationTurn]) -> None:
    """Mark turns that share audio with another speaker (sweep line)."""
    events: list[tuple[float, int, DiarizationTurn]] = []
    for turn in turns:
        events.append((turn.start, 1, turn))
        events.append((turn.end, -1, turn))
    events.sort(key=lambda e: (e[0], e[1]))
    active: set[int] = set()
    by_id = {id(t): t for t in turns}
    for _, kind, turn in events:
        if kind == 1:
            for other_id in active:
                other = by_id[other_id]
                if other.speaker_id != turn.speaker_id:
                    turn.overlap = True
                    other.overlap = True
                    turn.speaker_candidates = sorted(set(turn.speaker_candidates) | {other.speaker_id})
                    other.speaker_candidates = sorted(set(other.speaker_candidates) | {turn.speaker_id})
            active.add(id(turn))
        else:
            active.discard(id(turn))


def write_rttm(turns: list[DiarizationTurn], path: str | Path, recording_id: str = "meeting") -> Path:
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    with target.open("w", encoding="utf-8") as fh:
        for turn in sorted(turns, key=lambda t: t.start):
            fh.write(
                f"SPEAKER {recording_id} 1 {turn.start:.3f} {max(0.0, turn.end - turn.start):.3f} "
                f"<NA> <NA> {turn.speaker_id} <NA> <NA>\n"
            )
    return target


# ---------------------------------------------------------------------------
# Embedding diarizer (no token required)
# ---------------------------------------------------------------------------


@dataclass
class _EmbedWindow:
    start: float
    end: float
    embedding: np.ndarray
    label: int = -1
    margin: float = 0.0
    candidates: list[int] = field(default_factory=list)


class EmbeddingDiarizer:
    """pyannote WeSpeaker embeddings + cosine agglomerative clustering."""

    def __init__(self, settings: Settings) -> None:
        self.settings = settings
        self.device = resolve_device(settings.diarization.device)
        if self.device == "cuda":
            try:
                import torch

                if not torch.cuda.is_available():
                    self.device = "cpu"
            except Exception:
                self.device = "cpu"
        self._model = None

    @property
    def model(self):
        if self._model is None:
            import torch
            from pyannote.audio import Model

            model_name = self.settings.diarization.embedding_model
            logger.info("Loading pyannote embedding model %s on %s", model_name, self.device)
            try:
                model = Model.from_pretrained(model_name)
            except Exception as exc:
                raise DiarizationError(
                    f"Could not load diarization embedding model '{model_name}'. "
                    "The first run needs internet access. "
                    f"Original error: {exc}"
                ) from exc
            self._model = model.to(torch.device(self.device)).eval()
        return self._model

    # ------------------------------------------------------------------
    def diarize(self, wav_path: str | Path, progress: ProgressCallback | None = None) -> DiarizationResult:
        started = time.time()
        source = Path(wav_path)
        import soundfile as sf

        with sf.SoundFile(str(source)) as fh:
            duration = len(fh) / fh.samplerate
            sample_rate = fh.samplerate
        if duration < 0.5:
            return DiarizationResult(
                engine="pyannote-embedding",
                duration=duration,
                warnings=["Recording is too short for speaker diarization."],
            )
        if sample_rate != 16000:
            raise DiarizationError(f"Diarization expects 16 kHz audio, got {sample_rate} Hz")

        if progress:
            progress(0.02, "Detecting speech")
        intervals = detect_speech(
            source,
            min_speech_seconds=self.settings.diarization.min_speech_seconds,
            progress=lambda f, m: progress(0.02 + 0.13 * f, m) if progress else None,
        )
        if not intervals:
            return DiarizationResult(
                engine="pyannote-embedding",
                duration=duration,
                warnings=["No speech detected; speaker diarization was skipped."],
            )

        windows = self._build_windows(duration, intervals)
        if not windows:
            return DiarizationResult(
                engine="pyannote-embedding",
                duration=duration,
                warnings=["Speech was detected but too short for reliable embeddings."],
            )
        logger.info("Diarization: %d embedding windows over %.1fs", len(windows), duration)
        self._embed_windows(source, windows, progress)

        # Drop failed embeddings.
        windows = [
            w
            for w in windows
            if w.embedding is not None
            and w.embedding.size > 0
            and np.isfinite(w.embedding).all()
        ]
        if not windows:
            raise DiarizationError("Embedding extraction produced no usable vectors")
        x = np.vstack([w.embedding for w in windows]).astype(np.float32)
        x = _l2_normalize(x)

        if progress:
            progress(0.82, "Clustering voices")
        labels, k, cluster_stats, warnings = self._cluster(x, windows, intervals)
        windows_np = np.array(labels, dtype=int)
        centroids = _centroids(x, windows_np)

        if progress:
            progress(0.88, "Building speaker timeline")
        turns = self._turns_from_windows(windows, windows_np, centroids, duration, intervals)
        turns = _merge_adjacent(turns)
        _mark_overlaps(turns)
        turns = _stable_speaker_ids(turns)
        speakers = sorted({t.speaker_id for t in turns})
        stats = {
            "embedding_windows": len(windows),
            "speech_seconds": round(sum(i.duration for i in intervals), 2),
            "speech_ratio": round(sum(i.duration for i in intervals) / max(duration, 1e-9), 3),
            "clusters": k,
            "cluster_stats": cluster_stats,
            "turn_count": len(turns),
            "elapsed_seconds": round(time.time() - started, 2),
        }
        logger.info(
            "Diarization done in %.1fs: %d turns, %d speakers, %d windows",
            stats["elapsed_seconds"],
            len(turns),
            len(speakers),
            len(windows),
        )
        return DiarizationResult(
            turns=turns,
            engine="pyannote-embedding/agglomerative",
            num_speakers=len(speakers),
            speakers=speakers,
            duration=duration,
            warnings=warnings,
            stats=stats,
        )

    # ------------------------------------------------------------------
    def _build_windows(self, duration: float, intervals: list[SpeechInterval]) -> list[_EmbedWindow]:
        cfg = self.settings.diarization
        win = max(1.0, cfg.window_seconds)
        step = max(0.2, cfg.step_seconds)
        if win > duration:
            win = duration
        # 10 ms speech mask for fast overlap calculation.
        resolution = 0.01
        n = int(math.ceil(duration / resolution)) + 1
        mask = np.zeros(n, dtype=bool)
        for interval in intervals:
            a = max(0, int(interval.start / resolution))
            b = min(n, int(math.ceil(interval.end / resolution)))
            mask[a:b] = True
        cumulative = np.concatenate([[0], np.cumsum(mask)])
        starts = np.arange(0.0, max(0.0, duration - win) + step * 0.5, step)
        if starts.size == 0 or starts[-1] < duration - win:
            starts = np.append(starts, max(0.0, duration - win))
        windows: list[_EmbedWindow] = []
        for start in starts:
            end = min(duration, start + win)
            a = int(start / resolution)
            b = int(math.ceil(end / resolution))
            speech_seconds = float(cumulative[min(n, b)] - cumulative[min(n, a)]) * resolution
            if speech_seconds < max(0.5, 0.45 * (end - start)):
                continue
            windows.append(_EmbedWindow(float(start), float(end), np.zeros(0, dtype=np.float32)))
        return windows

    def _embed_windows(
        self,
        source: Path,
        windows: list[_EmbedWindow],
        progress: ProgressCallback | None,
    ) -> None:
        import soundfile as sf
        import torch

        model = self.model
        device = torch.device(self.device)
        batch_size = 16 if self.device == "cuda" else 8
        cfg = self.settings.diarization
        total = len(windows)
        with sf.SoundFile(str(source)) as fh:
            rate = fh.samplerate
            expected = int(round(cfg.window_seconds * rate))
            position = 0
            for batch_start in range(0, total, batch_size):
                batch = windows[batch_start : batch_start + batch_size]
                arrays = []
                for window in batch:
                    fh.seek(int(round(window.start * rate)))
                    length = max(1, int(round((window.end - window.start) * rate)))
                    block = fh.read(length, dtype="float32", always_2d=True)
                    mono = block.mean(axis=1) if block.shape[1] > 1 else block[:, 0]
                    if mono.size < expected:
                        mono = np.pad(mono, (0, expected - mono.size))
                    elif mono.size > expected:
                        mono = mono[:expected]
                    arrays.append(mono)
                tensor = torch.from_numpy(np.stack(arrays)).unsqueeze(1).to(device)
                try:
                    with torch.inference_mode():
                        embeddings = model(tensor)
                    embeddings = embeddings.detach().float().cpu().numpy()
                except RuntimeError as exc:
                    if "out of memory" in str(exc).lower() and batch_size > 1:
                        logger.warning("Embedding batch OOM; retrying one by one")
                        embeddings = []
                        for arr in arrays:
                            item = torch.from_numpy(arr).view(1, 1, -1).to(device)
                            with torch.inference_mode():
                                embeddings.append(model(item).detach().float().cpu().numpy()[0])
                        embeddings = np.stack(embeddings)
                    else:
                        raise DiarizationError(f"Embedding extraction failed: {exc}") from exc
                for window, embedding in zip(batch, embeddings):
                    window.embedding = np.asarray(embedding, dtype=np.float32)
                position += len(batch)
                if progress:
                    progress(0.15 + 0.65 * position / total, "Extracting voice embeddings")

    def _cluster(
        self,
        x: np.ndarray,
        windows: list[_EmbedWindow],
        intervals: list[SpeechInterval],
    ) -> tuple[list[int], int, dict, list[str]]:
        from sklearn.cluster import AgglomerativeClustering
        from sklearn.metrics import silhouette_score

        cfg = self.settings.diarization
        n = len(x)
        total_speech = sum(i.duration for i in intervals)
        warnings: list[str] = []
        if n < 3 or total_speech < 6.0:
            labels = [0] * n
            return labels, 1, {"0": round(total_speech, 1)}, warnings
        expected = max(1, int(cfg.num_speakers))
        max_k = min(expected, n)
        if cfg.force_num_speakers and total_speech >= max(8.0, cfg.min_cluster_seconds * max_k):
            k = max_k
        else:
            best_k, best_score = 1, -1.0
            # Auto mode is not capped at three: evaluate 2..max_speakers.
            upper = max(2, min(int(cfg.max_speakers), n))
            for candidate in range(2, upper + 1):
                try:
                    trial = AgglomerativeClustering(
                        n_clusters=candidate, metric="cosine", linkage="average"
                    ).fit_predict(x)
                    if len(set(trial)) < 2:
                        continue
                    score = float(silhouette_score(x, trial, metric="cosine"))
                    if score > best_score:
                        best_k, best_score = candidate, score
                except Exception:
                    continue
            k = best_k if best_score > 0.10 else 1
        if k <= 1:
            return [0] * n, 1, {"0": round(total_speech, 1)}, warnings
        labels = AgglomerativeClustering(
            n_clusters=k, metric="cosine", linkage="average"
        ).fit_predict(x).tolist()
        # A few centroid reassignment steps reduce boundary noise.
        labels_arr = np.array(labels, dtype=int)
        for _ in range(3):
            centroids = _centroids(x, labels_arr)
            distances = 1.0 - x @ centroids.T
            new_labels = np.argmin(distances, axis=1)
            if np.array_equal(new_labels, labels_arr):
                break
            # Never let a reassignment silently empty a cluster: that would
            # reduce the requested speaker count and create a bogus zero
            # centroid (which also breaks overlap-confidence estimates).
            if len(set(new_labels.tolist())) < k:
                break
            labels_arr = new_labels
        # Compact labels to 0..k-1.  Agglomerative output can contain gaps after
        # refinement; gaps would become empty centroids.
        unique = sorted(set(labels_arr.tolist()))
        remap = {old: new for new, old in enumerate(unique)}
        labels_arr = np.array([remap[int(value)] for value in labels_arr], dtype=int)
        labels = labels_arr.tolist()
        stats: dict[str, float] = {}
        for label in sorted(set(labels)):
            cluster_windows = [w for w, lab in zip(windows, labels) if lab == label]
            stats[str(label + 1)] = round(
                sum(max(0.0, w.end - w.start) for w in cluster_windows) / max(1, len(cluster_windows)) * len(cluster_windows),
                1,
            )
        if len(stats) < expected:
            warnings.append(
                f"Only {len(stats)} distinct voice(s) had enough speech; expected {expected}."
            )
        for label, seconds in stats.items():
            if seconds < cfg.min_cluster_seconds:
                warnings.append(
                    f"One speaker cluster has only {seconds:.1f}s of speech; its turns may be unreliable."
                )
        return labels, len(set(labels)), stats, warnings

    def _turns_from_windows(
        self,
        windows: list[_EmbedWindow],
        labels: np.ndarray,
        centroids: np.ndarray,
        duration: float,
        intervals: list[SpeechInterval],
    ) -> list[DiarizationTurn]:
        frame = 0.10
        n_frames = max(1, int(math.ceil(duration / frame)))
        best_distance = np.full(n_frames, np.inf, dtype=np.float32)
        frame_label = np.full(n_frames, -1, dtype=int)
        frame_margin = np.zeros(n_frames, dtype=np.float32)
        frame_candidates: list[list[int]] = [[] for _ in range(n_frames)]
        x = _l2_normalize(np.vstack([w.embedding for w in windows]))
        distances = 1.0 - x @ centroids.T
        for index, window in enumerate(windows):
            center = (window.start + window.end) / 2.0
            a = max(0, int(window.start / frame))
            b = min(n_frames, int(math.ceil(window.end / frame)))
            times = (np.arange(a, b) + 0.5) * frame
            dist = np.abs(times - center)
            row = distances[index]
            order = np.argsort(row)
            top1, top2 = int(order[0]), int(order[1]) if row.size > 1 else int(order[0])
            margin = float(row[top2] - row[top1]) if row.size > 1 else 1.0
            update = dist < best_distance[a:b]
            if not update.any():
                continue
            idx = np.arange(a, b)[update]
            best_distance[idx] = dist[update]
            frame_label[idx] = int(labels[index])
            frame_margin[idx] = margin
            candidates = [f"SPEAKER_{top1 + 1:02d}", f"SPEAKER_{top2 + 1:02d}"]
            for i in idx:
                frame_candidates[int(i)] = candidates
        # Fill unassigned frames from neighbours (short gaps inside a window).
        last = -1
        for i in range(n_frames):
            if frame_label[i] >= 0:
                last = int(frame_label[i])
            elif last >= 0:
                frame_label[i] = last
        last = -1
        for i in range(n_frames - 1, -1, -1):
            if frame_label[i] >= 0:
                last = int(frame_label[i])
            elif last >= 0:
                frame_label[i] = last
        # Never emit a speaker turn over silence: the neighbour fill above is
        # only for short gaps inside a voiced region.  VAD intervals define the
        # legitimate speech frames.
        speech_mask = np.zeros(n_frames, dtype=bool)
        for interval in intervals:
            a = max(0, int(interval.start / frame))
            b = min(n_frames, int(math.ceil(interval.end / frame)))
            speech_mask[a:b] = True
        frame_label[~speech_mask] = -1
        # Remove isolated label flicker: a run shorter than 0.4 s between runs
        # of the same other speaker is relabelled to that speaker.
        runs = _runs(frame_label)
        for i, (a, b, label) in enumerate(runs):
            if (b - a) * frame >= 0.4:
                continue
            prev_label = runs[i - 1][2] if i > 0 else None
            next_label = runs[i + 1][2] if i + 1 < len(runs) else None
            if prev_label is not None and prev_label == next_label:
                frame_label[a:b] = prev_label
        # Rebuild runs, convert to turns, merge short turns.
        turns: list[DiarizationTurn] = []
        for a, b, label in _runs(frame_label):
            if label < 0 or b <= a:
                continue
            start, end = a * frame, min(duration, b * frame)
            if end - start < 0.05:
                continue
            overlap = float(np.median(frame_margin[a:b])) < self.settings.diarization.overlap_margin
            candidates = sorted({c for i in range(a, b) for c in frame_candidates[i]})
            turns.append(
                DiarizationTurn(
                    start=round(start, 3),
                    end=round(end, 3),
                    speaker_id=f"SPEAKER_{label + 1:02d}",
                    overlap=overlap,
                    speaker_candidates=candidates if overlap else [],
                )
            )
        # Merge tiny turns into the previous turn of the same speaker, or the
        # neighbouring turn when the tiny turn is clearly unstable.
        min_turn = self.settings.diarization.min_turn_seconds
        cleaned: list[DiarizationTurn] = []
        for turn in turns:
            if turn.end - turn.start < min_turn and cleaned:
                if cleaned[-1].speaker_id == turn.speaker_id:
                    cleaned[-1].end = turn.end
                    continue
            cleaned.append(turn)
        return cleaned


def _runs(labels: np.ndarray) -> list[tuple[int, int, int]]:
    if labels.size == 0:
        return []
    runs: list[tuple[int, int, int]] = []
    start = 0
    current = int(labels[0])
    for i in range(1, labels.size):
        value = int(labels[i])
        if value != current:
            runs.append((start, i, current))
            start, current = i, value
    runs.append((start, labels.size, current))
    return runs


def _l2_normalize(x: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(x, axis=1, keepdims=True)
    norms[norms == 0] = 1.0
    return x / norms


def _centroids(x: np.ndarray, labels: np.ndarray) -> np.ndarray:
    k = int(labels.max()) + 1 if labels.size else 1
    centroids = np.zeros((k, x.shape[1]), dtype=np.float32)
    for label in range(k):
        subset = x[labels == label]
        if len(subset) == 0:
            # Keep an empty cluster away from all points.
            centroids[label] = 0.0
        else:
            centroids[label] = subset.mean(axis=0)
    return _l2_normalize(centroids)


# ---------------------------------------------------------------------------
# Official pyannote pipeline (gated; requires HF token)
# ---------------------------------------------------------------------------


class PyannoteDiarizer:
    def __init__(self, settings: Settings, token: str) -> None:
        self.settings = settings
        self.device = resolve_device(settings.diarization.device)
        if self.device == "cuda":
            try:
                import torch

                if not torch.cuda.is_available():
                    self.device = "cpu"
            except Exception:
                self.device = "cpu"
        self.token = token
        self._pipeline = None
        self._load()

    def _load(self) -> None:
        from pyannote.audio import Pipeline
        import torch

        logger.info("Loading pyannote pipeline %s", self.settings.diarization.model)
        try:
            pipeline = Pipeline.from_pretrained(
                self.settings.diarization.model,
                token=self.token,
            )
        except Exception as exc:
            raise DiarizationError(
                f"Could not load pyannote pipeline '{self.settings.diarization.model}'. "
                "The model is gated: accept its conditions on Hugging Face and set "
                "HF_TOKEN. You can also use the ungated embedding engine.\n"
                f"Original error: {exc}"
            ) from exc
        if pipeline is None:
            raise DiarizationError(
                "pyannote returned no pipeline. Accept the model conditions on "
                "huggingface.co and check that HF_TOKEN has access."
            )
        try:
            pipeline.to(torch.device(self.device))
        except AttributeError:
            # Older pyannote pipelines expose .to() on the underlying model.
            model = getattr(pipeline, "model", None)
            if model is not None and hasattr(model, "to"):
                model.to(torch.device(self.device))
        self._pipeline = pipeline

    def diarize(self, wav_path: str | Path, progress: ProgressCallback | None = None) -> DiarizationResult:
        import soundfile as sf
        import torch

        with sf.SoundFile(str(wav_path)) as fh:
            audio = fh.read(dtype="float32", always_2d=True)
            rate = fh.samplerate
            duration = len(fh) / rate
        waveform = torch.from_numpy(audio.T).unsqueeze(0).contiguous()
        if progress:
            progress(0.05, "Running pyannote diarization")
        kwargs = {}
        if self.settings.diarization.force_num_speakers:
            kwargs["num_speakers"] = self.settings.diarization.num_speakers
        try:
            output = self._pipeline(
                {"waveform": waveform, "sample_rate": rate},
                **kwargs,
            )
        except TypeError:
            # Older pipelines may not accept num_speakers; retry without it.
            output = self._pipeline({"waveform": waveform, "sample_rate": rate})
        if progress:
            progress(0.85, "Building speaker timeline")
        annotation = getattr(output, "speaker_diarization", output)
        raw_turns: list[DiarizationTurn] = []
        for segment, _track, label in annotation.itertracks(yield_label=True):
            raw_turns.append(
                DiarizationTurn(
                    start=round(float(segment.start), 3),
                    end=round(float(segment.end), 3),
                    speaker_id=str(label),
                )
            )
        raw_turns = _merge_adjacent(sorted(raw_turns, key=lambda t: t.start))
        _mark_overlaps(raw_turns)
        turns = _stable_speaker_ids(raw_turns)
        speakers = sorted({t.speaker_id for t in turns})
        warnings: list[str] = []
        if len(speakers) != self.settings.diarization.num_speakers:
            warnings.append(
                f"pyannote returned {len(speakers)} speaker(s), expected "
                f"{self.settings.diarization.num_speakers}."
            )
        return DiarizationResult(
            turns=turns,
            engine=f"pyannote/{self.settings.diarization.model}",
            num_speakers=len(speakers),
            speakers=speakers,
            duration=duration,
            warnings=warnings,
            stats={"turn_count": len(turns), "device": self.device},
        )


def create_diarizer(settings: Settings, token: str | None = None):
    engine = (settings.diarization.engine or "auto").lower()
    token = token or settings.hf_token()
    if engine not in {"auto", "pyannote", "embedding"}:
        raise DiarizationError(
            f"Unknown diarization engine '{engine}' (expected auto, pyannote or embedding)"
        )
    if engine in {"auto", "pyannote"}:
        if token:
            try:
                return PyannoteDiarizer(settings, token)
            except DiarizationError as exc:
                if engine == "pyannote":
                    raise
                logger.warning("pyannote pipeline unavailable; using embedding engine: %s", exc)
        elif engine == "pyannote":
            raise DiarizationError(
                "The pyannote end-to-end pipeline requires a Hugging Face token. "
                "Set HF_TOKEN (or pass it in the UI) after accepting the model "
                "conditions, or select the ungated embedding engine."
            )
        else:
            logger.info("No HF token; using the ungated pyannote embedding diarizer")
    return EmbeddingDiarizer(settings)
