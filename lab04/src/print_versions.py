"""Print the Python version and the version of every pinned package.

Output is printed and also written to results/versions.txt of this lab.
"""
import platform
import sys
from importlib import metadata
from pathlib import Path

LAB_DIR = Path(__file__).resolve().parents[1]
REQUIREMENTS = LAB_DIR.parent / "requirements.txt"


def package_names():
    names = []
    for line in REQUIREMENTS.read_text(encoding="utf-8").splitlines():
        line = line.split("#")[0].strip()
        if line:
            names.append(line.split("==")[0].strip())
    return names


def main():
    lines = [
        f"python {sys.version.split()[0]}",
        f"platform {platform.platform()}",
        f"machine {platform.machine()}",
        f"processor {platform.processor() or 'unknown'}",
    ]
    for name in package_names():
        try:
            lines.append(f"{name} {metadata.version(name)}")
        except metadata.PackageNotFoundError:
            lines.append(f"{name} NOT INSTALLED")
    text = "\n".join(lines) + "\n"
    print(text, end="")
    out = LAB_DIR / "results" / "versions.txt"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(text, encoding="utf-8")


if __name__ == "__main__":
    main()
