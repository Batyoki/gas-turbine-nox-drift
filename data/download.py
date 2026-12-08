"""Download the UCI Gas Turbine CO and NOx Emission dataset (gt_2011..gt_2015.csv) into data/raw/."""
from pathlib import Path
import io
import urllib.request
import zipfile

URL = "https://archive.ics.uci.edu/static/public/551/gas+turbine+co+and+nox+emission+data+set.zip"
RAW = Path(__file__).resolve().parent / "raw"


def main():
    RAW.mkdir(parents=True, exist_ok=True)
    if all((RAW / f"gt_{y}.csv").exists() for y in range(2011, 2016)):
        print("already present:", RAW)
        return
    print("downloading", URL)
    data = urllib.request.urlopen(URL, timeout=120).read()
    zipfile.ZipFile(io.BytesIO(data)).extractall(RAW)
    print("done ->", RAW)


if __name__ == "__main__":
    main()
