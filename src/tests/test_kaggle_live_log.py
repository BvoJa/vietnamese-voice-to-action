"""Credential isolation and live-viewer checks without network or desktop use."""
import importlib.util
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

path = Path(__file__).resolve().parents[2] / "scripts/kaggle_live_log.py"
spec = importlib.util.spec_from_file_location("kaggle_live_log", path)
live = importlib.util.module_from_spec(spec)
spec.loader.exec_module(live)


class KaggleLiveLogTests(unittest.TestCase):
    def test_profile_overrides_inherited_credentials_without_mutating_them(self):
        with tempfile.TemporaryDirectory() as directory:
            env_file = Path(directory) / ".env"
            env_file.write_text('KAGGLE_SOLITUDESHU_USERNAME=solitudeshu\n'
                                'KAGGLE_SOLITUDESHU_KEY="test-key" # comment\n'
                                f'KAGGLE_SOLITUDESHU_CONFIG_DIR={directory}/config\n')
            with patch.dict(os.environ, {"KAGGLE_API_TOKEN": "other-token", "KAGGLE_KEY": "other-key"}):
                env = live.kaggle_environment(env_file)
                self.assertNotIn("KAGGLE_API_TOKEN", env)
                self.assertEqual(env["KAGGLE_KEY"], "test-key")
                self.assertEqual(env["KAGGLE_USERNAME"], "solitudeshu")
                self.assertEqual(os.environ["KAGGLE_KEY"], "other-key")
            env_file.write_text("KAGGLE_SOLITUDESHU_USERNAME=solitudeshu\n")
            with self.assertRaisesRegex(ValueError, "Missing"):
                live.kaggle_environment(env_file)

    def test_viewer_opens_vscode_tab_without_shell_interpolation(self):
        path = Path('/tmp/log with spaces;literal.log')
        with patch.object(live.shutil, "which", return_value="/usr/bin/code"), \
                patch.object(live.subprocess, "Popen") as launch:
            live.open_log(path)
        args = launch.call_args.args[0]
        self.assertEqual(args, ["/usr/bin/code", "--reuse-window", str(path)])
        self.assertNotIn("shell", launch.call_args.kwargs)
