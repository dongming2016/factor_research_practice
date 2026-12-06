import polars as pl
from pathlib import Path
from typing import Union
import os


class FileUtils:
    @staticmethod
    def save(
            panel_df: pl.DataFrame,
            output_path: Union[str, Path],
            compression: str = 'zstd') -> Path:
        out = Path(output_path)
        out.parent.mkdir(parents=True, exist_ok=True)
        tmp_path = out.with_suffix(f'{out.suffix}.tmp')
        panel_df.write_parquet(tmp_path, compression=compression, statistics=True)
        os.replace(tmp_path, out)
        return out