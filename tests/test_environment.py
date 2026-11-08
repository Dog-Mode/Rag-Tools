"""Dotenv is data, never shell code or an unrestricted process configuration."""
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from cadastro_rag.environment import load_environment


class EnvironmentTests(unittest.TestCase):
    def test_explicit_file_has_no_interpolation_and_metadata_has_no_secrets(self):
        with tempfile.TemporaryDirectory() as folder, patch.dict(os.environ, {}, clear=True):
            path = Path(folder)/".env"
            path.write_text('ANTHROPIC_API_KEY="test-secret-${HOME}"\nCLAUDE_MODEL=test-model\nPATH=bad\n', encoding="utf-8")
            metadata = load_environment(path)
            self.assertEqual(os.environ["ANTHROPIC_API_KEY"], "test-secret-${HOME}")
            self.assertNotIn("PATH", os.environ)
            self.assertNotIn("test-secret", str(metadata))

    def test_process_configuration_takes_precedence(self):
        with tempfile.TemporaryDirectory() as folder, patch.dict(os.environ, {"CLAUDE_MODEL": "process-model"}, clear=True):
            path = Path(folder)/".env"
            path.write_text("CLAUDE_MODEL=file-model", encoding="utf-8")
            load_environment(path)
            self.assertEqual(os.environ["CLAUDE_MODEL"], "process-model")
