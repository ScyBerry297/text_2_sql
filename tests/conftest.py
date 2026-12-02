import subprocess
import pytest
from sqlagent.db import Database


@pytest.fixture(scope="session")
def data_dir(tmp_path_factory):
    d = tmp_path_factory.mktemp("tpch")
    subprocess.run(["tpchgen-cli", "parquet", "-s", "0.01", "--output-dir", str(d)], check=True, capture_output=True)
    return d


@pytest.fixture(scope="session")
def db(data_dir):
    return Database(data_dir)
