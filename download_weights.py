import sys
import time
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent
RELEASE_DIR = ROOT / "release"

RELEASE_BASE_URL = "https://github.com/AstaPasta0/VenoScan/releases/download/v1.0.0"

# (filename, approx_mb, min_valid_mb)
WEIGHT_FILES = [
    ("venoscan_convnextv2_base_384_fp16.pt", 176.4, 150.0),
    ("venoscan_effnetv2_m_384_fp16.pt", 113.0, 95.0),
    ("yolov8m-oiv7.pt", 50.0, 40.0),
]


def is_valid_weight(path: Path, min_mb: float) -> bool:
    return path.exists() and (path.stat().st_size >= min_mb * (1024**2))


def download_file(url: str, dst: Path, min_mb: float, retries: int = 3) -> None:
    tmp = dst.with_suffix(dst.suffix + ".part")
    last_exc = None

    for attempt in range(1, retries + 1):
        try:
            print(f"Downloading {dst.name} (attempt {attempt}/{retries}) ...")
            req = urllib.request.Request(url, headers={"User-Agent": "VenoScan/1.0"})
            with urllib.request.urlopen(req, timeout=60) as resp, open(
                tmp, "wb"
            ) as out:
                total = int(resp.headers.get("Content-Length") or 0)
                done = 0
                while True:
                    chunk = resp.read(1024 * 1024)
                    if not chunk:
                        break
                    out.write(chunk)
                    done += len(chunk)
                    if total > 0:
                        pct = min(100.0, 100.0 * done / total)
                        sys.stdout.write(
                            f"\r  {done / (1024 ** 2):6.1f} / {total / (1024 ** 2):6.1f} MB ({pct:5.1f}%)"
                        )
                    else:
                        sys.stdout.write(f"\r  {done / (1024 ** 2):6.1f} MB downloaded")
                    sys.stdout.flush()
            sys.stdout.write("\n")

            got_mb = tmp.stat().st_size / (1024**2)
            if got_mb < min_mb:
                tmp.unlink(missing_ok=True)
                raise RuntimeError(
                    f"Downloaded file {dst.name} is too small ({got_mb:.1f} MB < {min_mb:.1f} MB)."
                )
            tmp.replace(dst)
            print(f"[OK] {dst.name} ({got_mb:.1f} MB)")
            return
        except Exception as exc:
            last_exc = exc
            if tmp.exists():
                tmp.unlink(missing_ok=True)
            if attempt < retries:
                time.sleep(2.0 * attempt)

    raise RuntimeError(f"Failed to download {url}: {last_exc}") from last_exc


def main() -> None:
    RELEASE_DIR.mkdir(parents=True, exist_ok=True)

    missing = []
    for name, approx_mb, min_mb in WEIGHT_FILES:
        fpath = RELEASE_DIR / name
        if is_valid_weight(fpath, min_mb):
            actual_mb = fpath.stat().st_size / (1024**2)
            print(f"[OK] {name} ({actual_mb:.1f} MB)")
        else:
            if fpath.exists():
                print(f"[WARN] {name} appears incomplete/corrupt — re-downloading...")
                fpath.unlink(missing_ok=True)
            missing.append((name, approx_mb, min_mb))

    if not missing:
        print("All 3 VenoScan release weights verified in release/.")
        return

    if "YOUR_USERNAME" in RELEASE_BASE_URL:
        print("[ACTION NEEDED] Model weights not found in release/.")
        print(
            "Download the 3 weight files from the GitHub Releases page into release/:"
        )
        for name, approx_mb, _ in missing:
            print(f"  - {name} (~{approx_mb:.1f} MB)")
        sys.exit(1)

    for name, _, min_mb in missing:
        download_file(f"{RELEASE_BASE_URL}/{name}", RELEASE_DIR / name, min_mb=min_mb)

    print("All 3 VenoScan release weights downloaded and verified in release/.")


if __name__ == "__main__":
    main()
