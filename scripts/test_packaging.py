"""Exercise publication rules and renaming in a disposable tree."""
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest
from unittest import mock

sys.dont_write_bytecode = True
import hygiene_audit
from hygiene_audit import BLOCK, BOUNDED, LIMIT, PATTERNS, ROOT, scan_file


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

    def test_escaped_spellings(self):
        forms = {
            "hex": lambda w: "".join(f"\\x{c:02x}" for c in w),
            "octal": lambda w: "".join(f"\\{c:03o}" for c in w),
            "unicode": lambda w: "".join(f"\\u{c:04X}" for c in w),
            "braced": lambda w: "".join(f"\\u{{{c:x}}}" for c in w),
            "long": lambda w: "".join(f"\\U{c:08x}" for c in w),
            "percent": lambda w: "".join(f"%{c:02X}" for c in w),
            "entity": lambda w: "".join(f"&#{c};" for c in w),
            "hex entity": lambda w: "".join(f"&#x{c:x};" for c in w),
            "dump": lambda w: " ".join(f"{c:02x}" for c in w),
            "array": lambda w: ",\n        ".join(f"0x{c:02X}" for c in w),
            "digits": lambda w: w.hex(),
            "odd digits": lambda w: "f" + w.hex(),
            "partial": lambda w: w[:2].decode() + f"\\x{w[2]:02x}" + w[3:].decode(),
        }
        hidden = self.root / ".hidden"
        small = 2048
        for category, word in PATTERNS:
            for name, spell in forms.items():
                with self.subTest(word=word, form=name), mock.patch.object(hygiene_audit, "BLOCK", small):
                    text = spell(word).encode()
                    self.assertNotIn(word, text.lower())
                    self.assertLess(len(text), small)
                    # Straddle the read boundary inside the spelling.
                    hidden.write_bytes(b"\xff" * (small - len(text) // 2) + b'"' + text + b'"')
                    self.assertIn(category, scan_file(hidden)[0])
        hidden.write_bytes(b"\xff" * (BLOCK - len(text) // 2) + b'"' + text + b'"')
        self.command("hygiene_audit.py", code=1)
        # Ordinary escapes, digests and identifiers that merely contain a short name stay clean.
        clean = ['"\\x00\\x7f\\n\\033[0m" %02x%% &#169; 0x1f, 0x8b, 0x08, 0x00',
                 "de ad be ef 00 11 22 33", bytes(range(32)).hex(),
                 *(f"cbl{w.decode()} {w.decode()}y un{w.decode()}" for w in BOUNDED)]
        hidden.write_text("\n".join(clean))
        self.assertEqual(scan_file(hidden)[0], set())
        self.command("hygiene_audit.py")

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
