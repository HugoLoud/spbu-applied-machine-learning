"""Load an integrity-checked copy of Toloka Relevance-2."""

import hashlib
from pathlib import Path
from urllib.request import urlopen
from zipfile import ZipFile

import pandas as pd

ROOT = Path(__file__).resolve().parent
URL = "https://tlk.s3.yandex.net/dataset/crowd-kit/relevance-2.zip"
SHA256 = "0d8b5c4ffdb042cc1435ac20933bcf3218310e0bcc6dd27baef5bcfe64973bef"


def load() -> tuple[pd.DataFrame, pd.Series]:
    path = ROOT / "data" / "relevance-2.zip"
    if not path.exists():
        path.parent.mkdir(exist_ok=True)
        with urlopen(URL, timeout=90) as response:
            payload = response.read()
        if hashlib.sha256(payload).hexdigest() != SHA256:
            raise ValueError("Unexpected download. Check the dataset URL.")
        path.write_bytes(payload)
    elif hashlib.sha256(path.read_bytes()).hexdigest() != SHA256:
        raise ValueError(f"Bad checksum. Remove {path} and run again.")

    with ZipFile(path) as archive:
        with archive.open("relevance-2/crowd_labels.csv") as file:
            votes = pd.read_csv(file).rename(columns={"performer": "worker"})
        with archive.open("relevance-2/gt.csv") as file:
            gold = pd.read_csv(file).set_index("task", verify_integrity=True)["label"]
    if votes.isna().any().any() or votes.duplicated(["worker", "task"]).any():
        raise ValueError("Missing or repeated votes.")
    if not gold.isin([0, 1]).all() or not votes.label.isin([0, 1]).all():
        raise ValueError("Labels must be binary.")
    return votes, gold
