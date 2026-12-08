"""write_dataset writes the 3D forms (VTK, GLB) for resistivity models only.

AEM data has layer tables too (gates, their STDs and InUse flags) but no layer
depths, so there is nothing to place in 3D and no warning to print about it.
"""

import json

import numpy as np
import pandas as pd
import pytest
from libaarhusxyz import GEX, XYZ

from aem_processes.dataset_utils import write_dataset

PER_LINE = 10
N = 2 * PER_LINE
N_GATES = 4
N_LAYERS = 5
THREE_D = {"model/vnd.vtk", "model/gltf-binary"}


def soundings(layer_data):
    """Two flight lines carrying layer_data, normalized as the processes do."""
    flightlines = pd.DataFrame({
        "Line": np.repeat([100101, 100201], PER_LINE),
        "UTMX": np.tile(np.arange(PER_LINE) * 25.0, 2) + 500000.0,
        "UTMY": np.repeat([4500000.0, 4501000.0], PER_LINE),
        "Topography": 1900.0,
    })
    xyz = XYZ({"flightlines": flightlines,
               "layer_data": {key: pd.DataFrame(table) for key, table in layer_data.items()},
               "model_info": {"projection": 32613, "scalefactor": 1.0}, "file_meta": {}})
    xyz.normalize(naming_standard="alc")
    return xyz


def data_shaped():
    return soundings({"Gate_Ch01": np.full((N, N_GATES), 1e-6),
                      "STD_Ch01": np.full((N, N_GATES), 0.03),
                      "InUse_Ch01": np.ones((N, N_GATES), dtype=np.int8)})


def model_shaped():
    thickness = np.full((N, N_LAYERS), 10.0)
    dep_bot = np.cumsum(thickness, axis=1)
    return soundings({"resistivity": np.full((N, N_LAYERS), 30.0),
                      "dep_top": dep_bot - thickness, "dep_bot": dep_bot})


def write(xyz, tmp_path):
    """Write xyz with write_dataset; the files of its root and of each part."""
    dataset_id = write_dataset(xyz, GEX({"General": {}}), "dataset", "process", "0",
                               f"file://{tmp_path}", {"auto_mkdir": True})
    with open(tmp_path / "processes/process/0/datasets" / dataset_id / "info.json") as f:
        info = json.load(f)
    assert len(info["parts"]) == 2
    return [set(info["files"])] + [set(part["files"]) for part in info["parts"].values()]


def test_data_is_written_without_3d_forms_or_a_warning(tmp_path, capsys):
    for files in write(data_shaped(), tmp_path):
        assert not files & THREE_D
    assert not list(tmp_path.rglob("*.vtk")) and not list(tmp_path.rglob("*.glb"))
    out = capsys.readouterr().out
    assert "VTK" not in out and "Warning" not in out


def test_a_resistivity_model_is_written_with_3d_forms(tmp_path, capsys):
    for files in write(model_shaped(), tmp_path):
        assert THREE_D <= files
    assert "Warning" not in capsys.readouterr().out


# --------------------------------------------------------------------------- fan-out store write
# Pass A (docs/plans/parallelization-cleanup.md §1): a fan-out write lands in the content-addressed
# store fragments/{hash}/{batch_id}/… (deviation 1), writes NO per-part .index.json marker
# (deviation 5 — the runner writes the single fragments/{hash}/info.json), and RETURNS the one-part
# manifest slice for the runner to fold into that marker.

def test_fan_out_write_lands_in_store_and_returns_slice(tmp_path):
    xyz = data_shaped().split_by_line()[100101]  # one line's data, as the pod would receive it
    xyz.normalize(naming_standard="alc")
    fragment_outputs = {}
    dataset_id = write_dataset(
        xyz, GEX({"General": {}}), "processed", "proc", "7",
        f"file://{tmp_path}", {"auto_mkdir": True},
        part="L100101", fragment_hash="abc123", batch_id="batch-xyz",
        fragment_outputs=fragment_outputs)

    # (1) data files live under fragments/{hash}/{batch_id}/{dataset_id}/parts/, NOT processes/…
    store_dir = tmp_path / "fragments" / "abc123" / "batch-xyz" / dataset_id / "parts"
    assert (store_dir / "L100101.msgpack").exists()
    assert not (tmp_path / "processes").exists()
    # (5) no .index.json marker anywhere — the runner owns the single commit marker
    assert not list(tmp_path.rglob("*.index.json"))

    # the returned slice is the one-part manifest the runner folds into fragments/{hash}/info.json
    slice_ = fragment_outputs["processed"]
    assert slice_["id"] == dataset_id and slice_["dataset_name"] == "processed"
    assert set(slice_["parts"]) == {"L100101"}
    primary = slice_["parts"]["L100101"]["files"][slice_["mime_type"]]
    assert "/fragments/abc123/batch-xyz/" in primary


def test_fan_out_write_requires_store_coordinates():
    """A fan-out write without fragment_hash/batch_id is a programming error — the pod can only
    write under its fragment's store dir, so there is nowhere else for part files to go."""
    xyz = data_shaped()
    with pytest.raises(ValueError):
        write_dataset(xyz, GEX({"General": {}}), "processed", "proc", "7",
                      "file:///tmp/x", {"auto_mkdir": True}, part="L1")
