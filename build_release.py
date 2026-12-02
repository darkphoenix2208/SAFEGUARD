"""Build portable application and standalone browser demo archives."""
import argparse
import hashlib
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

ROOT = Path(__file__).resolve().parent
FILES = (
    "app.py app2.py make_walkthrough.py generate_demo.py evaluate_video.py evaluate_zone.py build_release.py config.yaml "
    "safeguard_botsort.yaml requirements.txt documentations/requirements.txt setup_and_run.bat "
    "setup_and_run.sh README.md test1.mp4 test_proximity.mp4 3078511-hd_1920_1080_30fps.mp4 "
    "evaluation_results.json tracker_comparison_results.json"
).split()
DIRECTORIES = ("modules", "survilleance", "frontend", "tests", "static", "weights", ".github")
EXCLUDE = {"__MACOSX", "__pycache__", "logs", "node_modules", "dist", ".pytest_cache", ".git"}
DEMO = ("guided-demo.html", "guided-demo.js", "workspace.css")


def build(output, checkpoint):
    files = {name: ROOT / name for name in FILES}
    files["yolov8s.pt"] = checkpoint
    for directory in DIRECTORIES:
        for path in (ROOT / directory).rglob("*"):
            if path.is_file() and not EXCLUDE.intersection(path.parts) and not path.name.startswith("._"):
                files[path.relative_to(ROOT).as_posix()] = path
    for path in (ROOT / "docs").glob("portfolio*"):
        if path.is_file():
            files[path.relative_to(ROOT).as_posix()] = path

    output.mkdir(parents=True, exist_ok=True)
    for name, contents in (
        ("Safeguard-AI.zip", files),
        ("Safeguard-Browser-Demo.zip", {**{name: ROOT / "static" / name for name in DEMO},
                                       "index.html": ROOT / "static" / "guided-demo.html"}),
    ):
        staged = output / (name + ".building")
        with ZipFile(staged, "w", ZIP_DEFLATED, compresslevel=2) as archive:
            for filename, source in sorted(contents.items()):
                archive.write(source, filename)
            weights = {}
            for filename, source in sorted(contents.items()):
                if source.suffix in {".pt", ".task"}:
                    with source.open("rb") as model:
                        weights[filename] = hashlib.file_digest(model, "sha256").hexdigest()
            if weights:
                archive.writestr("MODEL_SHA256SUMS.txt", "".join(f"{digest}  {file}\n" for file, digest in weights.items()))
        with ZipFile(staged) as archive:
            invalid = archive.testzip()
            if invalid:
                raise OSError(f"Archive verification failed at {invalid}")
        staged.replace(output / name)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ROOT / "release")
    parser.add_argument("--checkpoint", type=Path, default=ROOT / "yolov8s.pt")
    args = parser.parse_args()
    build(args.output, args.checkpoint)
