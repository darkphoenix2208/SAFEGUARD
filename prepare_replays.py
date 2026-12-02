"""Prepare lossless excerpts from videos and RGB sequence archives."""
import argparse
import json
from pathlib import Path
from zipfile import ZipFile

import cv2
import numpy as np


def read_video(path, start, end, stride):
    capture = cv2.VideoCapture(str(path))
    try:
        if not capture.isOpened() or not capture.set(cv2.CAP_PROP_POS_FRAMES, start):
            raise OSError(f"Cannot open or seek {path}")
        for index in range(start, end + 1):
            ok, frame = capture.read()
            if not ok:
                raise OSError(f"Cannot decode frame {index} in {path}")
            if (index - start) % stride == 0:
                yield capture.get(cv2.CAP_PROP_FPS) / stride, frame
    finally:
        capture.release()


def read_sequence(path, start, end, stride):
    with ZipFile(path) as archive:
        names = sorted(name for name in archive.namelist() if name.endswith(".png"))
        if end >= len(names):
            raise ValueError(f"Sequence {path} does not contain frame {end}")
        for index in range(start, end + 1, stride):
            frame = cv2.imdecode(np.frombuffer(archive.read(names[index]), dtype=np.uint8), cv2.IMREAD_COLOR)
            if frame is None:
                raise OSError(f"Cannot decode {names[index]} in {path}")
            yield 30 / stride, frame


def prepare(case, source_root, media_dir):
    source = case["source"]
    path = source_root / source["path"]
    start, end, stride = (source[key] for key in ("start_frame", "end_frame", "stride"))
    if any(type(value) is not int for value in (start, end, stride)) or not (0 <= start <= end and stride > 0):
        raise ValueError("Invalid excerpt frame range or stride")
    target = media_dir / case["video"]
    if path.resolve() == target.resolve() or target.suffix.lower() != ".avi":
        raise ValueError("Replay output must be an AVI file distinct from its source")
    target.parent.mkdir(parents=True, exist_ok=True)
    temporary = target.with_suffix(".partial.avi")
    read = read_sequence if path.suffix.lower() == ".zip" else read_video
    writer = None
    try:
        for fps, frame in read(path, start, end, stride):
            frame = cv2.resize(frame, (1280, 720))
            if writer is None:
                writer = cv2.VideoWriter(str(temporary), cv2.VideoWriter_fourcc(*"FFV1"), fps, frame.shape[:2][::-1])
                if not writer.isOpened():
                    raise OSError(f"Cannot encode {target}")
            writer.write(frame)
        writer.release()
        temporary.replace(target)
    finally:
        if writer is not None:
            writer.release()
        temporary.unlink(missing_ok=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifest", type=Path)
    parser.add_argument("--source-root", type=Path, required=True)
    parser.add_argument("--media-dir", type=Path, required=True)
    args = parser.parse_args()
    for case in json.loads(args.manifest.read_text(encoding="utf8")):
        prepare(case, args.source_root, args.media_dir)
        print(case["video"])


if __name__ == "__main__":
    main()
