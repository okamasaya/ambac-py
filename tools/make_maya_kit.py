"""Build the Maya beta kit (zip): START_HERE.txt, install_ambac.py, plug-ins/, scripts/ambac_py (pure Python),
examples/, tools/smoke_test.py, README.md.

    python tools/make_maya_kit.py [out_dir]

The testers need only Maya and numpy; nothing is pip-installed from this (private) repository.
"""
import re
import shutil
import sys
import tempfile
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PLUGIN = ROOT / "integrations" / "maya" / "plug-ins" / "ambac_check.py"

_SKIP = shutil.ignore_patterns("__pycache__", "*.pyc")


def build(out_dir: Path) -> Path:
    out_dir.mkdir(parents=True, exist_ok=True)
    version = re.search(r'^VERSION = "(.+)-beta"', PLUGIN.read_text(encoding="utf-8"), re.M).group(1)
    name = f"ambac_maya_beta_{version}"
    with tempfile.TemporaryDirectory() as tmp:
        kit = Path(tmp) / name
        shutil.copytree(ROOT / "integrations" / "maya" / "plug-ins", kit / "plug-ins", ignore=_SKIP)
        shutil.copytree(ROOT / "integrations" / "maya" / "examples", kit / "examples")
        shutil.copytree(ROOT / "src" / "ambac_py", kit / "scripts" / "ambac_py",
                        ignore=_SKIP)
        shutil.copytree(ROOT / "integrations" / "maya" / "tools", kit / "tools", ignore=_SKIP)
        shutil.copy(ROOT / "integrations" / "maya" / "install_ambac.py", kit / "install_ambac.py")
        shutil.copy(ROOT / "integrations" / "maya" / "README.md", kit / "README.md")
        text = (ROOT / "integrations" / "maya" / "START_HERE.txt").read_text(encoding="utf-8")
        (kit / "START_HERE.txt").write_text(text, encoding="utf-8-sig", newline="\r\n")      # for Notepad
        shutil.copy(ROOT / "integrations" / "maya" / "BETA_TEST.md", kit / "BETA_TEST.md")
        shutil.copy(ROOT / "LICENSE", kit / "LICENSE")
        shutil.copy(ROOT / "NOTICE", kit / "NOTICE")
        zpath = out_dir / f"{name}.zip"
        with zipfile.ZipFile(zpath, "w", zipfile.ZIP_DEFLATED) as z:
            for p in sorted(kit.rglob("*")):
                if p.is_file():
                    z.write(p, p.relative_to(Path(tmp)).as_posix())
    return zpath


if __name__ == "__main__":
    out = build(Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "dist")
    print(out, out.stat().st_size, "bytes")
