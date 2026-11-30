"""Exception hierarchy with actionable messages."""

from __future__ import annotations


class MeetingTranscriberError(Exception):
    """Base class for all application errors."""


class ConfigurationError(MeetingTranscriberError):
    pass


class MediaProbeError(MeetingTranscriberError):
    pass


class AudioExtractionError(MeetingTranscriberError):
    pass


class AudioPreprocessingError(MeetingTranscriberError):
    pass


class TranscriptionError(MeetingTranscriberError):
    pass


class DiarizationError(MeetingTranscriberError):
    pass


class AlignmentError(MeetingTranscriberError):
    pass


class ExportError(MeetingTranscriberError):
    pass


class JobStateError(MeetingTranscriberError):
    pass
