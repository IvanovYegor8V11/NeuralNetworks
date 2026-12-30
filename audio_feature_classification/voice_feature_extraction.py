import subprocess
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np


class OpenSMILE:
    def __init__(self, root_dir, config_path):
        self.executable = Path(root_dir).expanduser().resolve() / "bin/Win32/SMILExtract_Release.exe"
        self.opensmile_conf = Path(config_path).resolve()
        for path in (self.executable, self.opensmile_conf):
            if not path.is_file():
                raise FileNotFoundError(path)

    def process(self, wav_path):
        # The supplied audio is already WAV, so no ffmpeg conversion is needed.
        with TemporaryDirectory() as tmp:
            output = Path(tmp) / "features.csv"
            command = [
                str(self.executable), "-I", str(Path(wav_path).resolve()),
                "-C", str(self.opensmile_conf), "--csvoutput", str(output), "--timestampcsv", "0",
            ]
            subprocess.run(command, cwd=tmp, check=True, stdout=subprocess.PIPE,
                           stderr=subprocess.STDOUT)
            with output.open() as stream:
                header, row = stream.readlines()
            values = np.asarray(row.strip().split(";")[1:], dtype=np.float32)
            if len(values) != header.count(";") or not np.isfinite(values).all():
                raise ValueError(f"Invalid audio features for {wav_path}")
            return values
