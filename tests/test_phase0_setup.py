"""Phase 0 setup smoke tests for Movie Buddy."""

import importlib
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


class TestPhase0Setup(unittest.TestCase):
    """Verify Python version, folder layout, config files, and core free packages."""

    def test_python_version_is_3_11(self) -> None:
        self.assertEqual((sys.version_info.major, sys.version_info.minor), (3, 11))

    def test_project_structure_exists(self) -> None:
        expected_paths = [
            "src/__init__.py",
            "src/ingest/__init__.py",
            "src/retrieval/__init__.py",
            "src/guardrails/__init__.py",
            "src/app/__init__.py",
            "tests/__init__.py",
            "data/movie_buddy_starter_3000.xlsx",
            "docs/problemStatement.md",
            "docs/architecture.md",
            "docs/implementation.md",
            ".gitignore",
            ".env.example",
            ".python-version",
            "requirements.txt",
            "README.md",
        ]
        for rel in expected_paths:
            self.assertTrue((ROOT / rel).exists(), f"Missing expected path: {rel}")

    def test_gitignore_hides_env(self) -> None:
        gitignore_text = (ROOT / ".gitignore").read_text(encoding="utf-8")
        lines = {line.strip() for line in gitignore_text.splitlines()}
        self.assertIn(".env", lines)
        self.assertIn(".venv/", lines)

    def test_core_packages_import_without_torch(self) -> None:
        for module_name in (
            "openpyxl",
            "fastembed",
            "chromadb",
            "groq",
            "dotenv",
            "fastapi",
            "uvicorn",
        ):
            mod = importlib.import_module(module_name)
            self.assertIsNotNone(mod)

        # Ensure heavy forbidden libraries are not installed
        for forbidden in ("torch", "sentence_transformers"):
            with self.assertRaises(ModuleNotFoundError):
                importlib.import_module(forbidden)


if __name__ == "__main__":
    unittest.main()
