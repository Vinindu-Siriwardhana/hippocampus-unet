"""Fetch and unpack the labeled portion of MSD Task04."""
import hashlib
import re
import shutil
import tarfile
from pathlib import Path
from urllib.request import urlopen

ROOT = Path("data/Task04_Hippocampus")
ARCHIVE = Path("Task04_Hippocampus.tar")
URL = "https://msd-for-monai.s3-us-west-2.amazonaws.com/" + ARCHIVE.name
MD5 = "9d24dba78a72977dbd1d2e110310f31b"


def main():
    if not ARCHIVE.exists():
        partial = ARCHIVE.with_suffix(".part")
        with urlopen(URL, timeout=90) as response, partial.open("wb") as output:
            shutil.copyfileobj(response, output)
        if hashlib.md5(partial.read_bytes()).hexdigest() != MD5:
            raise ValueError("Incomplete dataset download. Run prepare.py again.")
        partial.replace(ARCHIVE)
    if hashlib.md5(ARCHIVE.read_bytes()).hexdigest() != MD5:
        raise ValueError(f"Archive differs from MONAI's checksum. Remove {ARCHIVE} and retry.")
    pattern = r"Task04_Hippocampus/(?:(?:imagesTr|labelsTr)/hippocampus_\d{3}\.nii\.gz|dataset\.json)"
    with tarfile.open(ARCHIVE) as archive:
        for member in archive:
            if member.isfile() and re.fullmatch(pattern, member.name):
                target = Path("data") / member.name
                target.parent.mkdir(parents=True, exist_ok=True)
                with archive.extractfile(member) as source, target.open("wb") as dest:
                    shutil.copyfileobj(source, dest)
    print(f"Prepared {len(list((ROOT / 'labelsTr').glob('*.nii.gz')))} labeled volumes.")


if __name__ == "__main__":
    main()
