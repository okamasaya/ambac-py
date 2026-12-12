"""Write the licences of the installed Python packages (those bundled into the backend) to one text file.

    python tools/windows_app/collect_licenses.py out.txt

pip-licenses broke on a package without a licence file (KeyError 'license_text', with PyAV); this uses
importlib.metadata only and prints what each package declares plus the text of its licence files."""
import sys
from importlib import metadata

SKIP = {"ambac-py", "pyinstaller", "pyinstaller-hooks-contrib", "pip-licenses", "prettytable", "altgraph",
        "pefile", "pywin32-ctypes", "pip", "setuptools", "wheel", "packaging", "wcwidth"}


def main(out):
    rows = []
    for d in metadata.distributions():
        name = d.metadata["Name"] or "?"
        if name.lower() in SKIP:
            continue
        lic = d.metadata.get("License-Expression") or d.metadata.get("License") or ""
        if len(lic) > 200 or not lic:
            cls = [c.split("::")[-1].strip() for c in d.metadata.get_all("Classifier") or [] if c.startswith("License")]
            lic = ", ".join(cls) or (lic[:200] + "..." if lic else "unknown")
        texts = []
        for f in d.files or []:
            low = f.name.lower()
            if any(k in low for k in ("license", "licence", "copying", "notice")) and "dist-info" in str(f.parent):
                try:
                    texts.append(f"--- {f}\n" + f.locate().read_bytes().decode("utf-8", "replace"))
                except OSError:
                    pass
        rows.append((name.lower(), f"=== {name} {d.version}\nLicense: {lic}\n" + "\n".join(texts)))
    with open(out, "w", encoding="utf-8") as fh:
        fh.write("\n\n".join(r for _, r in sorted(rows)))
    print(f"{len(rows)} packages -> {out}")


if __name__ == "__main__":
    main(sys.argv[1])
