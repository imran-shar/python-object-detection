"""Download the MobileNet-SSD model files (free, about 23 MB, one time).

The trained model is too big to keep in the repo, so it is fetched from
the public MobileNet-SSD GitHub repo instead:
    https://github.com/chuanqi305/MobileNet-SSD

Files saved into models/:
    MobileNetSSD_deploy.prototxt   (network definition, ~44 KB)
    MobileNetSSD_deploy.caffemodel (trained weights, ~23 MB)

Run once, then use detector.py. Needs internet; no account, no key.
"""

import os
import sys
import urllib.request

BASE_URL = "https://raw.githubusercontent.com/chuanqi305/MobileNet-SSD/master"
FILES = {
    "MobileNetSSD_deploy.prototxt": BASE_URL + "/deploy.prototxt",
    "MobileNetSSD_deploy.caffemodel": BASE_URL + "/mobilenet_iter_73000.caffemodel",
}
# The weights file is 23,306,119 bytes — a much smaller file means the
# download failed (e.g. GitHub returned an error page instead).
MIN_WEIGHTS_SIZE = 20_000_000

MODEL_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "models")


def download(filename, url, dest_dir=MODEL_DIR):
    """Download one file, showing progress in MB."""
    os.makedirs(dest_dir, exist_ok=True)
    dest = os.path.join(dest_dir, filename)
    print("Downloading %s ..." % filename)
    urllib.request.urlretrieve(url, dest)
    size = os.path.getsize(dest)
    print("  saved %s (%.2f MB)" % (dest, size / 1_000_000))
    return dest


def main():
    for filename, url in FILES.items():
        dest = download(filename, url)
        if filename.endswith(".caffemodel") and os.path.getsize(dest) < MIN_WEIGHTS_SIZE:
            print("ERROR: %s is too small (%d bytes) — download failed. "
                  "Delete models/ and try again." % (dest, os.path.getsize(dest)))
            return 1
    print("Done. Now run:  python detector.py samples/lena.jpg")
    return 0


if __name__ == "__main__":
    sys.exit(main())
