from types import SimpleNamespace

import pytest

from eval import streams


class Decoder:
    message = "The maximum pts value in seconds is unknown."

    def __init__(self, path, seek_mode):
        self.seek_mode = seek_mode

    @property
    def metadata(self):
        if self.seek_mode == "approximate":
            raise ValueError(self.message)
        return SimpleNamespace(end_stream_seconds=10.0, num_frames=None, average_fps=None)


def test_a_video_whose_end_is_unknown_is_opened_in_the_exact_mode(monkeypatch):
    monkeypatch.setattr(streams, "VideoDecoder", Decoder)
    assert streams.open_decoder("a.mp4", "approximate").seek_mode == "exact"
    assert streams.open_decoder("a.mp4", "exact").seek_mode == "exact"


def test_a_video_whose_number_of_frames_is_unknown_is_opened_in_the_exact_mode(monkeypatch):
    class Frames(Decoder):
        message = "The number of frames is unknown."

    monkeypatch.setattr(streams, "VideoDecoder", Frames)
    assert streams.open_decoder("a.mp4", "approximate").seek_mode == "exact"


def test_a_decoder_that_cannot_even_be_opened_for_the_same_reason_falls_back(monkeypatch):
    class Refuses(Decoder):
        def __init__(self, path, seek_mode):
            super().__init__(path, seek_mode)
            if seek_mode == "approximate":
                raise ValueError(self.message)

    monkeypatch.setattr(streams, "VideoDecoder", Refuses)
    assert streams.open_decoder("a.mp4", "approximate").seek_mode == "exact"


def test_any_other_error_is_raised(monkeypatch):
    class Broken(Decoder):
        @property
        def metadata(self):
            raise ValueError("something else")

    monkeypatch.setattr(streams, "VideoDecoder", Broken)
    with pytest.raises(ValueError, match="something else"):
        streams.open_decoder("a.mp4", "approximate")


class Frames:
    """A decoder whose header claims more frames than the video has, in the approximate mode."""

    def __init__(self, path, seek_mode):
        self.seek_mode = seek_mode
        self.metadata = SimpleNamespace(end_stream_seconds=10.0, num_frames=None, average_fps=None)


def fake_decode(decoder, times, preprocess):
    if decoder.seek_mode == "approximate":
        raise RuntimeError("Requested next frame while there are no more frames left to decode.")
    return [object()] * len(times), list(times)


def test_a_video_that_runs_out_of_frames_is_decoded_again_in_the_exact_mode(monkeypatch):
    monkeypatch.setattr(streams, "VideoDecoder", Frames)
    monkeypatch.setattr(streams, "_decode", fake_decode)
    frames, pts, times = streams.decode_video("a.mp4", "approximate", lambda _: [0.0, 1.0], None)
    assert len(frames) == 2 and pts == times == [0.0, 1.0]


def test_another_decoding_error_is_raised(monkeypatch):
    def broken(decoder, times, preprocess):
        raise RuntimeError("something else")

    monkeypatch.setattr(streams, "VideoDecoder", Frames)
    monkeypatch.setattr(streams, "_decode", broken)
    with pytest.raises(RuntimeError, match="something else"):
        streams.decode_video("a.mp4", "approximate", lambda _: [0.0], None)
