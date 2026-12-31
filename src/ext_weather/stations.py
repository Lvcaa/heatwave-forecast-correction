"""Download daily maximum temperatures measured at weather stations.

config/stations.csv holds one station per city. ECA&D publishes a single large zip;
only the needed files are read from it. The result is one CSV per city in
data/raw/stations.
"""
import gzip
import io
import zipfile

import pandas as pd
import requests

from ext_weather.ingest import RAW, ROOT

STATIONS = ROOT / "config" / "stations.csv"
ECAD_URL = "https://knmi-ecad-assets-prd.s3.amazonaws.com/download/ECA_blend_tx.zip"
NOAA_URL = "https://www.ncei.noaa.gov/pub/data/ghcn/daily/by_station/{}.csv.gz"
FIRST_DAY = "1991-01-01"


class RemoteFile(io.RawIOBase):
    """A file on a web server, read in pieces so that zipfile can open it."""

    def __init__(self, url):
        self.url, self.position, self.session = url, 0, requests.Session()
        response = self.session.head(url, timeout=60)
        response.raise_for_status()
        self.size = int(response.headers["Content-Length"])

    def readable(self):
        return True

    def seekable(self):
        return True

    def tell(self):
        return self.position

    def seek(self, offset, whence=io.SEEK_SET):
        self.position = {io.SEEK_SET: 0, io.SEEK_CUR: self.position,
                         io.SEEK_END: self.size}[whence] + offset
        return self.position

    def readinto(self, buffer):
        end = min(self.position + len(buffer), self.size) - 1
        if end < self.position:
            return 0
        response = self.session.get(
            self.url, headers={"Range": f"bytes={self.position}-{end}"}, timeout=120)
        response.raise_for_status()
        if response.status_code != 206:
            raise RuntimeError("The server ignored the partial download request")
        buffer[:len(response.content)] = response.content
        self.position += len(response.content)
        return len(response.content)


def parse_ecad(text):
    """Keep valid readings (quality code 0) and convert from tenths of a degree."""
    lines = text.splitlines()
    header = next(i for i, line in enumerate(lines)
                  if line.replace(" ", "").startswith("STAID,"))
    table = pd.read_csv(io.StringIO("\n".join(lines[header:])), skipinitialspace=True)
    table.columns = table.columns.str.strip()
    table = table[table["Q_TX"] == 0]
    return pd.Series(table["TX"].to_numpy() / 10,
                     pd.to_datetime(table["DATE"].astype(str)), name="tmax")


def parse_noaa(text):
    """Keep maximum temperatures that passed quality checks, in degrees."""
    table = pd.read_csv(io.StringIO(text), header=None, usecols=[1, 2, 3, 5],
                        names=["station", "date", "element", "value", "m", "quality", "s", "t"],
                        dtype={"m": str, "quality": str, "s": str, "t": str})
    table = table[(table["element"] == "TMAX") & table["quality"].isna()]
    return pd.Series(table["value"].to_numpy() / 10,
                     pd.to_datetime(table["date"].astype(str)), name="tmax")


def download():
    stations = pd.read_csv(STATIONS)
    folder = RAW / "stations"
    folder.mkdir(parents=True, exist_ok=True)
    wanted = [row for row in stations.itertuples()
              if not (folder / f"{row.city}.csv").exists()]
    archive = None
    for row in wanted:
        print(f"Downloading {row.city}: {row.station_name} ({row.source})", flush=True)
        if row.source == "ECA&D":
            if archive is None:
                archive = zipfile.ZipFile(io.BufferedReader(RemoteFile(ECAD_URL), 1 << 20))
            name = f"TX_STAID{int(row.station_id):06d}.txt"
            readings = parse_ecad(archive.read(name).decode("latin-1"))
        else:
            response = requests.get(NOAA_URL.format(row.station_id), timeout=120)
            response.raise_for_status()
            readings = parse_noaa(gzip.decompress(response.content).decode())
        readings = readings.sort_index().loc[FIRST_DAY:]
        temporary = folder / f"{row.city}.tmp"
        readings.rename_axis("date").to_csv(temporary)
        temporary.replace(folder / f"{row.city}.csv")
    return len(stations)


if __name__ == "__main__":
    print(f"Station readings ready for {download()} cities")
