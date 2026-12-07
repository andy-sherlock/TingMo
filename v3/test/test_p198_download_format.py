"""P198: yt-dlp downloads video and audio as separate files (split-download)."""
import sys
import types
import tempfile
import unittest
from pathlib import Path
from unittest.mock import MagicMock, patch

sys.path.insert(0, str(Path(__file__).parent.parent))

_fake_yt_dlp = types.ModuleType("yt_dlp")
_mock_ydl_cls = MagicMock()
_fake_yt_dlp.YoutubeDL = _mock_ydl_cls
class TestSplitDownload(unittest.TestCase):
    """Verify yt-dlp downloads video-only and audio-only as separate files."""

    def setUp(self):
        from backend.core import video_downloader

        self.enterContext(patch.dict(sys.modules, {"yt_dlp": _fake_yt_dlp}))
        self.enterContext(patch.object(video_downloader, "verify_safe_url", return_value=True))
        self.enterContext(patch.object(video_downloader, "_guard_download_requests"))
        self.output_dir = self.enterContext(tempfile.TemporaryDirectory())
        self.picture = Path(self.output_dir) / "test_video.mp4"
        self.audio = Path(self.output_dir) / "test_audio.m4a"
        self.picture.write_bytes(b"picture")
        self.audio.write_bytes(b"audio")
        _mock_ydl_cls.reset_mock()
        mock_ydl = MagicMock()
        _mock_ydl_cls.return_value.__enter__ = MagicMock(return_value=mock_ydl)
        _mock_ydl_cls.return_value.__exit__ = MagicMock(return_value=False)
        mock_ydl.extract_info.return_value = {"title": "test", "ext": "mp4"}
        self._call_count = 0
        def _prep_filename(info):
            self._call_count += 1
            if self._call_count == 1:
                return str(self.picture)
            return str(self.audio)
        mock_ydl.prepare_filename.side_effect = _prep_filename

    def test_returns_tuple_of_video_and_audio(self):
        """download_video must return (video_path, audio_path) tuple."""
        from backend.core.video_downloader import download_video
        result = download_video("https://example.com/video", self.output_dir)
        self.assertIsNotNone(result)
        self.assertIsInstance(result, tuple)
        self.assertEqual(len(result), 2)
        video_path, audio_path = result
        self.assertEqual(video_path, str(self.picture))
        self.assertEqual(audio_path, str(self.audio))

    def test_video_format_is_best_video_only(self):
        """First download must request video-only stream."""
        from backend.core.video_downloader import download_video
        download_video("https://example.com/video", self.output_dir)
        first_call_opts = _mock_ydl_cls.call_args_list[0][0][0]
        self.assertIn("bestvideo", first_call_opts["format"])
        self.assertNotIn("bestaudio", first_call_opts["format"])

    def test_audio_format_is_best_audio_only(self):
        """Second download must request audio-only stream."""
        from backend.core.video_downloader import download_video
        download_video("https://example.com/video", self.output_dir)
        self.assertGreaterEqual(len(_mock_ydl_cls.call_args_list), 2)
        second_call_opts = _mock_ydl_cls.call_args_list[1][0][0]
        self.assertIn("bestaudio", second_call_opts["format"])

    def test_video_fail_returns_none(self):
        """If video download fails, return None (not a partial tuple)."""
        mock_ydl = MagicMock()
        _mock_ydl_cls.return_value.__enter__ = MagicMock(return_value=mock_ydl)
        mock_ydl.extract_info.side_effect = Exception("network error")

        from backend.core.video_downloader import download_video
        result = download_video("https://example.com/video", self.output_dir)
        self.assertIsNone(result)

    def test_audio_fail_returns_video_with_none_audio(self):
        """If audio download fails, return (video_path, None)."""
        mock_ydl = MagicMock()
        _mock_ydl_cls.return_value.__enter__ = MagicMock(return_value=mock_ydl)
        call_count = [0]
        def _extract(url, download=True):
            call_count[0] += 1
            if call_count[0] == 1:
                return {"title": "test", "ext": "mp4"}
            raise Exception("audio unavailable")
        mock_ydl.extract_info.side_effect = _extract
        mock_ydl.prepare_filename.return_value = str(self.picture)

        from backend.core.video_downloader import download_video
        result = download_video("https://example.com/video", self.output_dir)
        self.assertIsNotNone(result)
        video_path, audio_path = result
        self.assertEqual(video_path, str(self.picture))
        self.assertIsNone(audio_path)


if __name__ == '__main__':
    unittest.main()
