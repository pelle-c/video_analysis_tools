import argparse
from contextlib import redirect_stdout
import io
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import video_analyzer


class FolderAnalysisTests(unittest.TestCase):
    def test_folder_filters_sorts_and_continues_after_failure(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            for name in ["b.MP4", "a.mp4", "notes.txt"]:
                (root / name).touch()
            (root / "nested.mp4").mkdir()
            args = argparse.Namespace(video_path=directory, self_test=False)
            output = io.StringIO()
            with patch.object(video_analyzer, "parse_args", return_value=args), patch.object(
                video_analyzer, "run_single", side_effect=[1, 0]
            ) as run, redirect_stdout(output):
                self.assertEqual(video_analyzer.main(), 1)
            self.assertEqual(
                [call.args[0].video_path for call in run.call_args_list],
                [str(root / "a.mp4"), str(root / "b.MP4")],
            )
            self.assertEqual(args.video_path, directory)
            self.assertIn("1 succeeded, 1 failed", output.getvalue())

    def test_empty_folder_fails_without_loading_model(self):
        with tempfile.TemporaryDirectory() as directory:
            args = argparse.Namespace(video_path=directory, self_test=False)
            with patch.object(video_analyzer, "parse_args", return_value=args), patch.object(
                video_analyzer, "run_single"
            ) as run, redirect_stdout(io.StringIO()):
                self.assertEqual(video_analyzer.main(), 1)
                run.assert_not_called()

    def test_self_test_without_video_path(self):
        args = argparse.Namespace(video_path=None, self_test=True)
        with patch.object(video_analyzer, "parse_args", return_value=args), patch.object(
            video_analyzer, "run_single", return_value=0
        ) as run:
            self.assertEqual(video_analyzer.main(), 0)
            run.assert_called_once_with(args)


if __name__ == "__main__":
    unittest.main()
