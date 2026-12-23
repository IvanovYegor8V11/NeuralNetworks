import csv
import subprocess
from pathlib import Path
from tempfile import TemporaryDirectory


class OpenSMILE:
    def __init__(self, root_dir, config_path):
        self.exe = Path(root_dir) / "bin/Win32/SMILExtract_Release.exe"
        self.config = Path(config_path)
        for path in (self.exe, self.config):
            if not path.is_file():
                raise FileNotFoundError(path)

    def process(self, wav_path):
        with TemporaryDirectory() as tmp:
            output = Path(tmp) / "features.csv"
            result = subprocess.run(
                [self.exe, "-I", wav_path, "-C", self.config, "-csvoutput", output],
                stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                creationflags=subprocess.CREATE_NO_WINDOW,
            )
            if result.returncode or not output.exists():
                raise RuntimeError(f"{wav_path}: {result.stdout[-500:]}")
            with output.open(newline="") as stream:
                row, = csv.DictReader(stream, delimiter=";")
            return [float(v) for k, v in row.items() if k not in ("name", "frameTime")]
