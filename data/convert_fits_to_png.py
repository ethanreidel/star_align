import argparse
import json
from pathlib import Path

import cv2
import numpy as np


def read_fits(path: Path) -> np.ndarray:
    cards = []
    with path.open("rb") as fits_file:
        while True:
            block = fits_file.read(2880)
            if len(block) != 2880:
                raise ValueError(f"Invalid FITS header: {path}")
            block_cards = [block[i : i + 80].decode("ascii") for i in range(0, 2880, 80)]
            cards.extend(block_cards)
            if any(card.startswith("END") for card in block_cards):
                break

        header = {}
        for card in cards:
            if card[8:10] != "= ":
                continue
            value = card[10:].split("/", 1)[0].strip().strip("'")
            header[card[:8].strip()] = value

        if int(header["BITPIX"]) != 16 or int(header["NAXIS"]) != 2:
            raise ValueError(f"Only 16-bit, 2D FITS images are supported: {path}")

        width = int(header["NAXIS1"])
        height = int(header["NAXIS2"])
        raw = np.fromfile(fits_file, dtype=">i2", count=width * height)
        if raw.size != width * height:
            raise ValueError(f"Incomplete FITS image data: {path}")

    bzero = float(header.get("BZERO", 0))
    bscale = float(header.get("BSCALE", 1))
    pixels = raw.reshape(height, width).astype(np.float32) * bscale + bzero
    return np.clip(pixels, 0, 65535).astype(np.uint16)


def histogram_percentile(histogram: np.ndarray, percentile: float) -> int:
    target = histogram.sum() * percentile / 100
    return int(np.searchsorted(np.cumsum(histogram), target))


def main() -> None:
    parser = argparse.ArgumentParser(description="Convert RGGB FITS light frames to 8-bit grayscale PNGs.")
    parser.add_argument("input_dir", type=Path)
    parser.add_argument("output_dir", type=Path)
    parser.add_argument("--low-percentile", type=float, default=0.5)
    parser.add_argument("--high-percentile", type=float, default=99.9)
    args = parser.parse_args()

    paths = sorted(args.input_dir.glob("Light*.fits"))
    if not paths:
        raise SystemExit(f"No Light*.fits files found in {args.input_dir}")
    if not 0 <= args.low_percentile < args.high_percentile <= 100:
        raise SystemExit("Percentiles must satisfy 0 <= low < high <= 100")

    histogram = np.zeros(65536, dtype=np.uint64)
    shape = None
    for path in paths:
        gray = cv2.cvtColor(read_fits(path), cv2.COLOR_BayerRGGB2GRAY)
        if shape is None:
            shape = gray.shape
        elif gray.shape != shape:
            raise ValueError(f"Frame dimensions differ: {path}")
        histogram += np.bincount(gray.ravel(), minlength=65536).astype(np.uint64)

    low = histogram_percentile(histogram, args.low_percentile)
    high = histogram_percentile(histogram, args.high_percentile)
    if high <= low:
        raise ValueError("The selected intensity range is empty")

    args.output_dir.mkdir(parents=True, exist_ok=True)
    scale = 255 / (high - low)
    for path in paths:
        gray = cv2.cvtColor(read_fits(path), cv2.COLOR_BayerRGGB2GRAY)
        png = np.clip((gray.astype(np.float32) - low) * scale, 0, 255).astype(np.uint8)
        output_path = args.output_dir / f"{path.stem}.png"
        if not cv2.imwrite(str(output_path), png, [cv2.IMWRITE_PNG_COMPRESSION, 3]):
            raise OSError(f"Could not write {output_path}")

    metadata = {
        "source": str(args.input_dir),
        "frame_count": len(paths),
        "width": shape[1],
        "height": shape[0],
        "output": "8-bit grayscale PNG",
        "bayer_conversion": "RGGB to grayscale",
        "intensity_mapping": {
            "scope": "global across all light frames",
            "low_percentile": args.low_percentile,
            "low_value": low,
            "high_percentile": args.high_percentile,
            "high_value": high,
        },
    }
    (args.output_dir / "conversion.json").write_text(json.dumps(metadata, indent=2) + "\n")
    print(f"Converted {len(paths)} frames at {shape[1]}x{shape[0]}; mapped {low}..{high} to 0..255")


if __name__ == "__main__":
    main()
