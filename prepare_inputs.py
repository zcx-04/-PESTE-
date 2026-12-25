import argparse
import hashlib
from pathlib import Path
from zipfile import ZipFile

ROOT = Path(__file__).resolve().parent


def stage(read):
    for line in (ROOT / "INPUTS.sha256").read_text(encoding="utf-8").splitlines():
        digest, rel = line.split("  ", 1)
        target = (ROOT / rel).resolve()
        if ROOT not in target.parents:
            raise ValueError("Unexpected input path")
        data = read(rel)
        if hashlib.sha256(data).hexdigest() != digest:
            raise ValueError(f"Original input differs from expected version: {rel}")
        if target.exists():
            if target.read_bytes() != data:
                raise FileExistsError(f"Refusing to overwrite a different file: {rel}")
            continue
        target.parent.mkdir(parents=True, exist_ok=True)
        with target.open("xb") as stream:
            stream.write(data)
    print("Original inputs and verification fixtures are ready. No models were run.")


def main():
    parser = argparse.ArgumentParser(description='Copy only verified original inputs and test fixtures. No estimation or source edits.')
    parser.add_argument(
        "source", type=Path, help="Original SEPCR ZIP or its extracted project folder"
    )
    path = parser.parse_args().source
    if path.is_dir():
        if (path / "SEPCR/data/source.xlsx").is_file():
            path = path / "SEPCR"
        stage(lambda rel: (path / rel).read_bytes())
    else:
        with ZipFile(path) as z:
            files = [
                s
                for s in z.namelist()
                if s == "data/source.xlsx" or s.endswith("/data/source.xlsx")
            ]
            if len(files) != 1:
                raise ValueError("Expected one SEPCR workbook")
            prefix = files[0][: -len("data/source.xlsx")]
            stage(lambda rel: z.read(prefix + rel))


if __name__ == "__main__":
    main()
