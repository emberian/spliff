"""Exercise publication rules and renaming in a disposable tree."""
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest

sys.dont_write_bytecode = True
from hygiene_audit import BLOCK, LIMIT, PATTERNS, ROOT


class Packaging(unittest.TestCase):
    def setUp(self):
        work = tempfile.TemporaryDirectory()
        self.addCleanup(work.cleanup)
        self.root = Path(work.name)
        self.readme = self.root / "README.md"
        shutil.copyfile(ROOT / "README.md", self.readme)
        (self.root / "scripts").mkdir()
        for file in ("hygiene_audit.py", "rename_project.py"):
            shutil.copyfile(ROOT / "scripts" / file, self.root / "scripts" / file)

    def command(self, script, *args, code=0):
        result = subprocess.run([sys.executable, self.root / "scripts" / script, *args],
                                capture_output=True, text=True)
        self.assertEqual(result.returncode, code, result.stdout + result.stderr)
        return result

    def test_content(self):
        self.command("hygiene_audit.py")
        for _, word in PATTERNS:
            with self.subTest(word=word):
                (self.root / ".hidden").write_bytes(b"\xff" * (BLOCK - 1) + word.upper())
                self.command("hygiene_audit.py", code=1)

    def test_paths_and_large_files(self):
        for name in ("target", ".lake"):
            folder = self.root / "nested" / name
            folder.mkdir(parents=True)
            (folder / "small").touch()
            self.command("hygiene_audit.py", code=1)
            shutil.rmtree(folder)
        link = self.root / "link"
        link.symlink_to(self.readme)
        self.command("hygiene_audit.py", code=1)
        link.unlink()
        with (self.root / "oversized").open("wb") as stream:
            stream.truncate(LIMIT + 1)
        self.command("hygiene_audit.py", code=1)

    def test_rename(self):
        args = ("rename_project.py", "--name", "Example One", "--slug", "example-one")
        self.command(*args)
        one = self.readme.read_text()
        self.assertTrue(one.startswith("# Example One\n"))
        self.assertIn("\ncd example-one\n", one)
        self.command(*args)
        self.command(*args[:-1], "../bad", code=2)
        self.assertEqual(self.readme.read_text(), one)
        self.command("hygiene_audit.py")
        self.readme.write_text(one + "\n# Ambiguous\n")
        original = self.readme.read_bytes()
        self.command("rename_project.py", "--name", "Two", "--slug", "two", code=2)
        self.assertEqual(self.readme.read_bytes(), original)


if __name__ == "__main__":
    unittest.main()
