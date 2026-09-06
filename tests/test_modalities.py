"""Tests for image and audio pre-processing."""

from __future__ import annotations

import base64
import io
import wave

import numpy as np
import pytest
from PIL import Image

from ai_doctor.config import Settings
from ai_doctor.exceptions import InvalidInputError
from ai_doctor.modalities.audio import as_audio_file, write_wav
from ai_doctor.modalities.vision import downscale, encode_image, load_image, to_data_url


@pytest.fixture
def small_settings() -> Settings:
    return Settings(max_image_pixels=256, _env_file=None)  # type: ignore[call-arg]


class TestLoadImage:
    def test_accepts_a_pil_image(self, sample_image):
        assert load_image(sample_image).size == (64, 48)

    def test_accepts_png_bytes(self, sample_image_bytes):
        assert load_image(sample_image_bytes).size == (64, 48)

    def test_accepts_a_file_path(self, sample_image, tmp_path):
        path = tmp_path / "rash.png"
        sample_image.save(path)
        assert load_image(path).size == (64, 48)
        assert load_image(str(path)).size == (64, 48)

    def test_accepts_a_file_like_object(self, sample_image_bytes):
        assert load_image(io.BytesIO(sample_image_bytes)).size == (64, 48)

    def test_accepts_a_uint8_numpy_array(self):
        array = np.zeros((10, 12, 3), dtype=np.uint8)
        assert load_image(array).size == (12, 10)

    def test_accepts_a_float_numpy_array_scaled_zero_to_one(self):
        array = np.full((8, 8, 3), 0.5, dtype=np.float32)
        image = load_image(array)
        assert image.size == (8, 8)
        assert image.mode == "RGB"

    def test_flattens_transparency_onto_white(self):
        transparent = Image.new("RGBA", (10, 10), (255, 0, 0, 0))
        image = load_image(transparent)
        assert image.mode == "RGB"
        assert image.getpixel((0, 0)) == (255, 255, 255)

    def test_converts_greyscale_to_rgb(self):
        # X-rays commonly arrive as single-channel images.
        assert load_image(Image.new("L", (10, 10), 128)).mode == "RGB"

    def test_rejects_none(self):
        with pytest.raises(InvalidInputError, match="No image"):
            load_image(None)

    def test_rejects_a_missing_file(self, tmp_path):
        with pytest.raises(InvalidInputError, match="not found"):
            load_image(tmp_path / "nope.png")

    def test_rejects_empty_bytes(self):
        with pytest.raises(InvalidInputError, match="empty"):
            load_image(b"")

    def test_rejects_bytes_that_are_not_an_image(self):
        with pytest.raises(InvalidInputError, match="decode"):
            load_image(b"this is definitely not a PNG")

    def test_rejects_an_unsupported_type(self):
        with pytest.raises(InvalidInputError, match="Unsupported"):
            load_image(12345)


class TestDownscale:
    def test_shrinks_an_oversized_image_and_keeps_the_aspect_ratio(self):
        result = downscale(Image.new("RGB", (2000, 1000)), 500)
        assert result.size == (500, 250)

    def test_leaves_a_small_image_untouched(self):
        original = Image.new("RGB", (100, 80))
        assert downscale(original, 500) is original

    def test_never_collapses_an_edge_to_zero(self):
        result = downscale(Image.new("RGB", (1000, 3)), 100)
        assert min(result.size) >= 1


class TestEncodeImage:
    def test_produces_decodable_jpeg_base64(self, sample_image, small_settings):
        decoded = base64.b64decode(encode_image(sample_image, small_settings))
        assert Image.open(io.BytesIO(decoded)).format == "JPEG"

    def test_data_url_has_the_prefix_a_vision_model_expects(self, sample_image, small_settings):
        assert to_data_url(sample_image, small_settings).startswith("data:image/jpeg;base64,")

    def test_downscaling_actually_shrinks_the_payload(self, small_settings):
        large = Image.new("RGB", (3000, 2000), (120, 90, 80))
        assert len(encode_image(large, small_settings)) < 200_000


class TestWriteWav:
    def test_writes_mono_16bit_pcm(self, tmp_path, sample_recording):
        rate, samples = sample_recording
        path = write_wav(tmp_path / "out.wav", samples, rate)
        with wave.open(str(path), "rb") as handle:
            assert handle.getnchannels() == 1
            assert handle.getsampwidth() == 2
            assert handle.getframerate() == rate
            assert handle.getnframes() == len(samples)

    def test_downmixes_stereo_to_mono(self, tmp_path):
        stereo = np.zeros((1000, 2), dtype=np.int16)
        path = write_wav(tmp_path / "stereo.wav", stereo, 16_000)
        with wave.open(str(path), "rb") as handle:
            assert handle.getnchannels() == 1
            assert handle.getnframes() == 1000

    def test_accepts_int16_input_unchanged(self, tmp_path):
        samples = np.array([0, 1000, -1000, 32767], dtype=np.int16)
        path = write_wav(tmp_path / "int16.wav", samples, 16_000)
        with wave.open(str(path), "rb") as handle:
            restored = np.frombuffer(handle.readframes(4), dtype=np.int16)
        assert np.array_equal(restored, samples)

    def test_scales_float_audio_into_the_int16_range(self, tmp_path):
        samples = np.array([0.0, 1.0, -1.0], dtype=np.float32)
        path = write_wav(tmp_path / "float.wav", samples, 16_000)
        with wave.open(str(path), "rb") as handle:
            restored = np.frombuffer(handle.readframes(3), dtype=np.int16)
        assert restored[1] == 32767
        assert restored[2] == -32767

    def test_rejects_an_empty_recording(self, tmp_path):
        with pytest.raises(InvalidInputError, match="empty"):
            write_wav(tmp_path / "empty.wav", np.array([], dtype=np.int16), 16_000)


class TestAsAudioFile:
    def test_yields_an_existing_path_untouched(self, tmp_path, sample_recording):
        rate, samples = sample_recording
        source = write_wav(tmp_path / "note.wav", samples, rate)
        with as_audio_file(source) as path:
            assert path == source
        assert source.exists(), "an input file the caller owns must not be deleted"

    def test_materialises_a_gradio_tuple_and_cleans_up(self, sample_recording):
        with as_audio_file(sample_recording) as path:
            assert path.is_file()
            assert path.suffix == ".wav"
            captured = path
        assert not captured.exists()

    def test_materialises_raw_bytes_and_cleans_up(self, tmp_path, sample_recording):
        rate, samples = sample_recording
        data = write_wav(tmp_path / "src.wav", samples, rate).read_bytes()
        with as_audio_file(data) as path:
            assert path.read_bytes() == data
            captured = path
        assert not captured.exists()

    def test_cleans_up_even_when_the_body_raises(self, sample_recording):
        captured = None
        with pytest.raises(RuntimeError), as_audio_file(sample_recording) as path:
            captured = path
            raise RuntimeError("boom")
        assert captured is not None and not captured.exists()

    def test_rejects_none(self):
        with pytest.raises(InvalidInputError, match="No audio"), as_audio_file(None):
            pass

    def test_rejects_a_missing_file(self, tmp_path):
        with pytest.raises(InvalidInputError, match="not found"):
            with as_audio_file(tmp_path / "nope.wav"):
                pass

    def test_rejects_empty_bytes(self):
        with pytest.raises(InvalidInputError, match="empty"), as_audio_file(b""):
            pass

    def test_rejects_an_unsupported_type(self):
        with pytest.raises(InvalidInputError, match="Unsupported"), as_audio_file(3.14):
            pass
