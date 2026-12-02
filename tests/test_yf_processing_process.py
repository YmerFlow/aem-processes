"""The ymerflow-processing process types, end to end against a local store.

A synthetic delivery is imported the way the platform imports one
(``import_skytem``), then processed and QC'd through the process types, so the
input is exactly what a real platform dataset looks like.
"""

import contextlib
import json
import os
import subprocess
import sys

import numpy as np
import pandas as pd
import pytest
from libaarhusxyz import GEX, XYZ

from aem_processes.import_process import LibaarhusXYZImporter
from aem_processes.yf_processing_process import REPORT_MIME, YFProcessTEM, YFQCTEM

N_GATES = 12
PER_LINE = 30


# ── A delivery, as files ─────────────────────────────────────────────────────

def write_delivery(directory, moments):
    """A SkyTEM-shaped XYZ and GEX: two lines, the second flown too high."""
    opens = np.logspace(-5, -2.5, N_GATES)
    closes = opens * 1.25
    general = {"GateTime": np.column_stack([(opens + closes) / 2, opens, closes]),
               "TxLoopArea": 342.0}
    gex = {"General": general}
    for number, (moment, current) in enumerate(moments, start=1):
        general[f"NumberOfTurns{moment}"] = 1.0
        gex[f"Channel{number}"] = {
            "NoGates": float(N_GATES), "TransmitterMoment": moment,
            "TxApproximateCurrent": current, "UniformDataSTD": 0.03,
            "ReceiverPolarizationXYZ": "Z", "RemoveInitialGates": 0.0,
            "GateTimeShift": 0.0, "MeaTimeDelay": 0.0}
    gex_path = directory / "delivery.gex"
    with open(gex_path, "wb") as f:
        GEX(gex).dump(f)

    n = 2 * PER_LINE
    flightlines = pd.DataFrame({
        "Line": np.repeat([100101, 100201], PER_LINE),
        "Flight": np.repeat([1, 2], PER_LINE),
        "UTMX": np.tile(np.arange(PER_LINE) * 25.0, 2) + 500000.0,
        "UTMY": np.repeat([4500000.0, 4501000.0], PER_LINE),
        "Topography": 1900.0,
        "TxAltitude": np.r_[np.full(PER_LINE, 35.0), np.full(PER_LINE, 80.0)],
        "TxPitch": np.linspace(-2, 2, n),
        "TxRoll": np.linspace(1, -1, n),
        "GdSpeed": 85.0,
    })
    times = (opens + closes) / 2
    layer_data = {}
    for number, _ in enumerate(moments, start=1):
        decay = 1e-6 * number * (times / 1e-5) ** -1.5
        layer_data[f"Gate_Ch{number:02d}"] = pd.DataFrame(np.tile(decay, (n, 1)))
        layer_data[f"STD_Ch{number:02d}"] = pd.DataFrame(np.full((n, N_GATES), 0.03))
    xyz_path = directory / "delivery.xyz"
    XYZ({"flightlines": flightlines, "layer_data": layer_data,
         "model_info": {}, "file_meta": {}}).dump(str(xyz_path))
    return xyz_path, gex_path


def storage(tmp_path, process_id):
    return {"process_id": process_id, "project_id": "test", "version": "0",
            "storage_base": f"file://{tmp_path}/store",
            # A local store needs its directories made; object stores do not.
            "storage_kwargs": {"auto_mkdir": True}}


def dataset_dir(url):
    """The local directory of a dataset, from its root.msgpack URL."""
    return url.split("file://", 1)[1].rsplit("/", 1)[0]


def info(url):
    with open(f"{dataset_dir(url)}/info.json") as f:
        return json.load(f)


def report(url):
    with open(info(url)["files"][REPORT_MIME].split("file://", 1)[1]) as f:
        return json.load(f)


@pytest.fixture(params=[(("LM", 9.0),), (("LM", 9.0), ("HM", 110.0))],
                ids=["single-moment", "dual-moment"])
def imported(request, tmp_path):
    """A delivery imported into the store; its root.msgpack URL."""
    xyz_path, gex_path = write_delivery(tmp_path, request.param)
    result = LibaarhusXYZImporter.run(
        storage_context=storage(tmp_path, "import"),
        xyzfile=f"file://{xyz_path}", gexfile=f"file://{gex_path}",
        scalefactor=1.0, projection=32613)
    return result["outputs"]["imported_data"]


def bundled_steps(name):
    from ymerflow_processing.pipeline import Pipeline
    return [{step: params} for step, params in Pipeline.load(name).steps]


# ── The form ─────────────────────────────────────────────────────────────────

@pytest.mark.parametrize("process, bundled", [(YFProcessTEM, "standard-processing"),
                                              (YFQCTEM, "acquisition-qc")])
def test_the_form_opens_with_the_bundled_pipeline(process, bundled):
    schema = process.schema()
    json.dumps(schema)  # the platform stores it as JSON
    steps = schema["properties"]["steps"]
    assert steps["default"] == bundled_steps(bundled)
    offered = [next(iter(api["properties"])) for api in steps["items"]["anyOf"]]
    in_pipeline = [next(iter(step)) for step in steps["default"]]
    assert offered[:len(in_pipeline)] == in_pipeline


def step_forms(process):
    """(step name, its argument schema) for every step a process type offers."""
    for api in process.schema()["properties"]["steps"]["items"]["anyOf"]:
        yield next(iter(api["properties"].items()))


#: One value of each JSON type, to check a field accepts what it declares.
SAMPLE = {"number": 1.5, "integer": 2, "string": "x", "boolean": True, "array": [], "object": {}}


@pytest.mark.parametrize("process", [YFProcessTEM, YFQCTEM])
def test_every_field_accepts_a_value_of_each_type_it_declares(process):
    """A field the platform's form cannot fill, or that rejects what it says it
    takes, cannot be entered at all. An enum field declares a type but accepts
    only its listed values, so it is filled from the enum; every other field is
    filled with a sample of each type it declares."""
    import jsonschema

    refused = []
    for step, arguments in step_forms(process):
        for name, field in arguments.get("properties", {}).items():
            if "enum" in field:
                declared = [(field.get("type"), field["enum"][0])]
            elif "anyOf" in field:
                declared = [(m.get("type"), SAMPLE.get(m.get("type"))) for m in field["anyOf"]]
            else:
                declared = [(field.get("type"), SAMPLE.get(field.get("type")))]
            for json_type, sample in declared:
                if json_type is None or not jsonschema.Draft7Validator(field).is_valid(sample):
                    refused.append(f"{step}.{name} ({json_type})")
    assert not refused, refused


def test_parameters_are_offered_in_signature_order():
    import inspect
    from ymerflow_processing.pipeline import load_steps

    for process in (YFProcessTEM, YFQCTEM):
        registered = load_steps(process.group)
        for step, arguments in step_forms(process):
            offered = list(arguments.get("properties", {}))
            signature = list(inspect.signature(registered[step]).parameters)
            assert offered == [p for p in signature if p in offered], step


def test_no_step_form_asks_for_the_dataset():
    """The process supplies it; a form field for it would be an object box on every step."""
    for process in (YFProcessTEM, YFQCTEM):
        for step, arguments in step_forms(process):
            assert "dataset" not in arguments.get("properties", {}), step
            assert "dataset" not in arguments.get("required", []), step


def test_without_the_library_the_form_is_a_bare_list(monkeypatch):
    monkeypatch.setitem(sys.modules, "ymerflow_processing.pipeline", None)
    steps = YFProcessTEM.schema()["properties"]["steps"]
    assert steps["type"] == "array" and "default" not in steps


# ── Processing ───────────────────────────────────────────────────────────────

def test_processing_writes_the_dataset_and_its_report(imported, tmp_path):
    result = YFProcessTEM.run(storage_context=storage(tmp_path, "process"),
                              input_data=imported, steps=bundled_steps("synthetic-data"))
    output = result["outputs"]["processed_data"]
    files = info(output)["files"]
    assert {"text/x-aarhusxyz", "text/x-aarhusxyz-gex", REPORT_MIME} <= set(files)
    names = [step["step"] for step in report(output)["steps"]]
    assert names[-3:] == ["set_noise_floor", "assign_uncertainty", "add_noise"]


def test_the_process_type_adds_nothing_to_the_library(imported, tmp_path):
    """The same pipeline run directly on the same two files gives the same data."""
    from ymerflow_processing.dataset import load
    from ymerflow_processing.pipeline import Pipeline, ProcessingRunner

    steps = bundled_steps("synthetic-data")
    result = YFProcessTEM.run(storage_context=storage(tmp_path, "process"),
                              input_data=imported, steps=steps)
    through_platform = XYZ(f"{dataset_dir(result['outputs']['processed_data'])}/root.xyz")

    source = dataset_dir(imported)
    direct, _ = ProcessingRunner(Pipeline({"kind": "filters", "steps": steps})).run(
        load(f"{source}/root.xyz", f"{source}/root.gex"))
    direct.survey.xyz.dump(str(tmp_path / "direct.xyz"))
    direct = XYZ(str(tmp_path / "direct.xyz"))

    assert set(through_platform.layer_data) == set(direct.layer_data)
    for key in direct.layer_data:
        np.testing.assert_array_equal(through_platform.layer_data[key].values,
                                      direct.layer_data[key].values, err_msg=key)


def test_the_output_keeps_the_platform_spelling(imported, tmp_path):
    """Reading the text form lowercases every name; the output must not."""
    from libaarhusxyz.export import msgpack as xyz_msgpack

    result = YFQCTEM.run(storage_context=storage(tmp_path, "qc"), input_data=imported,
                         steps=[{"height_above_ground": {"good_max": 45, "marginal_max": 65}}])
    output, _ = xyz_msgpack.load(result["outputs"]["qc_data"].split("file://", 1)[1],
                                 return_gex=True)
    assert "Gate_Ch01" in output.layer_data and "InUse_Ch01" in output.layer_data
    assert {"Line", "TxAltitude", "qs_height"} <= set(output.flightlines.columns)


def test_a_dataset_without_text_forms_is_read_from_its_msgpack(imported, tmp_path):
    path = f"{dataset_dir(imported)}/info.json"
    described = info(imported)
    del described["files"]["text/x-aarhusxyz"], described["files"]["text/x-aarhusxyz-gex"]
    with open(path, "w") as f:
        json.dump(described, f)
    result = YFProcessTEM.run(storage_context=storage(tmp_path, "process"),
                              input_data=imported, steps=bundled_steps("synthetic-data"))
    assert REPORT_MIME in info(result["outputs"]["processed_data"])["files"]


def test_an_unknown_step_fails_before_any_data_is_read(tmp_path):
    with pytest.raises(Exception, match="no_such_step"):
        YFProcessTEM.run(storage_context=storage(tmp_path, "process"),
                         input_data=f"file://{tmp_path}/nowhere/root.msgpack",
                         steps=[{"no_such_step": {}}])


def test_a_qc_step_in_a_processing_pipeline_says_where_it_belongs(tmp_path):
    with pytest.raises(Exception, match="qc"):
        YFProcessTEM.run(storage_context=storage(tmp_path, "process"),
                         input_data=f"file://{tmp_path}/nowhere/root.msgpack",
                         steps=[{"height_above_ground": {"good_max": 45, "marginal_max": 65}}])


# ── QC ───────────────────────────────────────────────────────────────────────

def test_out_of_spec_completes_and_says_so(imported, tmp_path):
    """The second line is flown at 80 m against a 65 m limit: a finding, not a failure."""
    result = YFQCTEM.run(storage_context=storage(tmp_path, "qc"), input_data=imported,
                         steps=[{"height_above_ground": {"good_max": 45, "marginal_max": 65}}])
    output = result["outputs"]["qc_data"]
    assert result["status"] == "success"
    assert report(output)["summary"]["worst_verdict"] == "OOS"
    assert "qs_height" in XYZ(f"{dataset_dir(output)}/root.xyz").flightlines.columns


def test_the_bundled_qc_pipeline_runs(imported, tmp_path):
    result = YFQCTEM.run(storage_context=storage(tmp_path, "qc"), input_data=imported,
                         steps=bundled_steps("acquisition-qc"))
    summary = report(result["outputs"]["qc_data"])["summary"]
    assert summary["worst_verdict"] == "OOS"


def test_a_step_that_raises_fails_the_run(imported, tmp_path):
    """Naming altimeter columns that are not there is a mistake, not a finding."""
    with pytest.raises(Exception):
        YFQCTEM.run(storage_context=storage(tmp_path, "qc"), input_data=imported,
                    steps=[{"altimeter_agreement": {"columns": ["nope", "nada"],
                                                    "good_max": 2.0, "marginal_max": 5.0}}])


# ── Manual edits ─────────────────────────────────────────────────────────────

def write_editor_diff(path, edits, key="InUse_Ch01"):
    """What the plot editor saves for one round: msgpack, a row per sounding
    touched, a column per gate touched labelled by its index, NaN elsewhere.

    ``edits`` is ``{(sounding, gate): 0 or 1}``.
    """
    soundings = sorted({s for s, _ in edits})
    gates = sorted({g for _, g in edits})
    columns = {g: [edits.get((s, g), np.nan) for s in soundings] for g in gates}
    diff = XYZ({"flightlines": pd.DataFrame({"apply_idx": [float(s) for s in soundings]}),
                "layer_data": {key: pd.DataFrame(columns)},
                "model_info": {"diff_dummy": np.nan}, "file_meta": {}})
    with open(path, "wb") as f:
        diff.to_msgpack(f)
    return f"file://{path}"


def in_use_of(url, key="InUse_Ch01"):
    from libaarhusxyz.export import msgpack as xyz_msgpack
    output, _ = xyz_msgpack.load(url.split("file://", 1)[1], return_gex=True)
    return output, output.layer_data[key].values


def part_msgpack(url, fline):
    """The data-msgpack URL of one flight-line part of a dataset."""
    files = info(url)["parts"][fline]["files"]
    return files["application/x-aarhusxyz-data-msgpack"]


SAVE_POINT = "save_intermediate_and_apply_diff"


def test_two_save_points_each_write_a_dataset_with_parts(imported, tmp_path):
    """Each save point is a dataset under its own name, with root and parts,
    returned in outputs before the final processed_data."""
    result = YFProcessTEM.run(storage_context=storage(tmp_path, "process"), input_data=imported,
                              steps=[{"cull_negatives": {}},
                                     {SAVE_POINT: {"name": "first"}},
                                     {SAVE_POINT: {"name": "second"}}])
    outputs = result["outputs"]
    assert list(outputs) == ["first", "second", "processed_data"]
    for name, url in outputs.items():
        described = info(url)
        assert described["dataset_name"] == name
        assert {"text/x-aarhusxyz", "application/geo+json"} <= set(described["files"])
        assert len(described["parts"]) == 2  # the two flight lines


def test_each_save_point_holds_the_state_before_its_own_edit(imported, tmp_path):
    """The snapshot goes out before the edit touches the mask: with a diff on
    the first save point, its dataset keeps the pre-edit mask, while the second
    save point and processed_data show the edit."""
    diff = write_editor_diff(tmp_path / "first_diff.msgpack", {(2, 3): 0})
    result = YFProcessTEM.run(storage_context=storage(tmp_path, "process"), input_data=imported,
                              steps=[{"cull_negatives": {}},
                                     {SAVE_POINT: {"name": "first", "diff": diff}},
                                     {SAVE_POINT: {"name": "second"}}])
    outputs = result["outputs"]
    assert set(outputs) == {"first", "second", "processed_data"}
    _, first = in_use_of(outputs["first"])
    _, second = in_use_of(outputs["second"])
    _, processed = in_use_of(outputs["processed_data"])
    assert first[2, 3] == 1       # snapshot taken before this point's edit
    assert first.sum() == first.size
    assert second[2, 3] == 0      # the edit shows at the next save point
    assert processed[2, 3] == 0   # and in the final output
    assert processed.sum() == processed.size - 1


def test_write_output_leaves_the_run_dataset_as_it_was(imported, tmp_path):
    """write_output must not modify the dataset, which the rest of the run uses:
    it writes a shallow copy, so no apply_idx column, no renaming and no changed
    values land on the run's own dataset."""
    from ymerflow_processing.dataset import load
    from aem_processes.yf_processing_process import _save_point_writer

    source = dataset_dir(imported)
    dataset = load(f"{source}/root.xyz", f"{source}/root.gex")
    xyz = dataset.survey.xyz
    before_flightlines = list(xyz.flightlines.columns)
    before_layers = {key: list(frame.columns) for key, frame in xyz.layer_data.items()}
    before_values = {key: frame.values.copy() for key, frame in xyz.layer_data.items()}
    before_info = dict(xyz.model_info)

    url = _save_point_writer(storage(tmp_path, "process"))("snapshot", dataset)

    assert url  # the runner records this on the report
    assert "apply_idx" not in xyz.flightlines.columns
    assert list(xyz.flightlines.columns) == before_flightlines
    assert {key: list(frame.columns) for key, frame in xyz.layer_data.items()} == before_layers
    assert dict(xyz.model_info) == before_info
    for key, frame in xyz.layer_data.items():
        np.testing.assert_array_equal(frame.values, before_values[key])


def test_a_diff_from_a_part_round_trips_through_its_apply_idx(imported, tmp_path):
    """The editor builds its diff from the part it plots, addressing soundings by
    the part's apply_idx. A diff so built, put on the save point and re-run,
    turns off exactly those gates in processed_data."""
    from libaarhusxyz.export import msgpack as xyz_msgpack

    steps = [{"cull_negatives": {}}, {SAVE_POINT: {"name": "sp"}}]
    first = YFProcessTEM.run(storage_context=storage(tmp_path, "process1"),
                             input_data=imported, steps=steps)
    part_url = part_msgpack(first["outputs"]["sp"], "100201")  # the second line
    part, _ = xyz_msgpack.load(part_url.split("file://", 1)[1], return_gex=True)
    apply_idx = int(part.flightlines["apply_idx"].iloc[0])
    assert apply_idx == PER_LINE  # the second line starts at row PER_LINE

    diff = write_editor_diff(tmp_path / "part_diff.msgpack", {(apply_idx, 4): 0})
    steps[1][SAVE_POINT]["diff"] = diff
    second = YFProcessTEM.run(storage_context=storage(tmp_path, "process2"),
                              input_data=imported, steps=steps)
    _, processed = in_use_of(second["outputs"]["processed_data"])
    assert processed[apply_idx, 4] == 0
    assert processed.sum() == processed.size - 1


def test_a_save_point_diff_in_storage_is_fetched_and_recorded_by_url(imported, tmp_path):
    """A save point's diff in storage is fetched like any other step input, and
    the report and processing history name the URL, not the local copy."""
    import fsspec

    local = write_editor_diff(tmp_path / "sp_edits.msgpack", {(2, 3): 0}).split("file://", 1)[1]
    url = f"memory://{tmp_path.name}/sp_edits.msgpack"
    with open(local, "rb") as src, fsspec.open(url, "wb") as dst:
        dst.write(src.read())

    result = YFProcessTEM.run(storage_context=storage(tmp_path, "process"), input_data=imported,
                              steps=[{"cull_negatives": {}},
                                     {SAVE_POINT: {"name": "sp", "diff": url}}])
    output_url = result["outputs"]["processed_data"]

    output, in_use = in_use_of(output_url)
    assert in_use[2, 3] == 0
    saved = [s for s in report(output_url)["steps"] if s["step"] == SAVE_POINT]
    assert [s["params"]["diff"] for s in saved] == [url]  # the URL, not a temporary file
    history = json.loads(output.model_info["processing_history"])
    assert [e["params"].get("diff") for e in history if e["step"] == SAVE_POINT] == [url]


def test_a_runner_without_write_output_runs_a_plain_pipeline_as_before(imported, tmp_path, monkeypatch):
    """An environment whose ymerflow-processing predates save points gets no
    write_output, and a pipeline without save points runs exactly as before."""
    import ymerflow_processing.pipeline as yfp

    class OldRunner(yfp.ProcessingRunner):
        def __init__(self, pipeline, steps=None, inventory=True):  # no write_output parameter
            super().__init__(pipeline, steps, inventory)

    monkeypatch.setattr(yfp, "ProcessingRunner", OldRunner)
    result = YFProcessTEM.run(storage_context=storage(tmp_path, "process"),
                              input_data=imported, steps=bundled_steps("synthetic-data"))
    assert set(result["outputs"]) == {"processed_data"}
    assert REPORT_MIME in info(result["outputs"]["processed_data"])["files"]


def run_apply_manual_edits(imported, tmp_path, key):
    from aem_processes.apply_manual_edits import ApplyManualEdits

    first = write_editor_diff(tmp_path / "round1.msgpack", {(2, 3): 0, (2, 5): 0}, key=key)
    second = write_editor_diff(tmp_path / "round2.msgpack", {(2, 3): 1, (4, 6): 0}, key=key)
    context = storage(tmp_path, "filter")
    result = ApplyManualEdits.run(storage_context=context, input=imported, diff=[first, second])
    return (f"{context['storage_base']}/processes/filter/0/datasets/"
            f"{result['dataset_id']}/root.msgpack")


def test_apply_manual_edits_applies_every_round_in_order(imported, tmp_path):
    """The other process the plot editor re-runs gets the same list, in the
    editor's own names."""
    url = run_apply_manual_edits(imported, tmp_path, key="InUse_Ch01")
    _, in_use = in_use_of(url)
    assert in_use[2, 3] == 1 and in_use[2, 5] == 0 and in_use[4, 6] == 0


def test_apply_manual_edits_fails_rather_than_drop_an_edit(imported, tmp_path):
    """An edit naming an array the dataset does not have fails the run."""
    with pytest.raises(KeyError, match="dbdt_inuse_ch1gt"):
        run_apply_manual_edits(imported, tmp_path, key="dbdt_inuse_ch1gt")


def test_apply_manual_edits_runs_in_a_fresh_interpreter(imported, tmp_path):
    """A job imports only its own process type, so the module must import what
    it uses itself rather than rely on another module having loaded it first."""
    diff = write_editor_diff(tmp_path / "round1.msgpack", {(2, 3): 0})
    script = ("import json, sys\n"
              "from aem_processes.apply_manual_edits import ApplyManualEdits\n"
              "context, input_url, diff = json.loads(sys.argv[1])\n"
              "ApplyManualEdits.run(storage_context=context, input=input_url, diff=[diff])\n")
    arguments = json.dumps([storage(tmp_path, "filter"), imported, diff])
    env = dict(os.environ, PYTHONPATH=os.pathsep.join(p for p in sys.path if p))
    done = subprocess.run([sys.executable, "-c", script, arguments],
                          env=env, capture_output=True, text=True)
    assert done.returncode == 0, done.stderr[-2000:]


def test_apply_manual_edits_is_named_for_what_it_does():
    from aem_processes.apply_manual_edits import ApplyManualEdits
    assert ApplyManualEdits.schema()["title"] == "Apply Manual Edits"


def test_the_schema_has_no_diff_and_a_process_level_diff_is_refused(tmp_path):
    """The process-level diff is gone — edits live on save points now. An old
    version still carrying one fails before anything is fetched, and says so."""
    assert "diff" not in YFProcessTEM.schema()["properties"]
    assert "diff" not in YFQCTEM.schema()["properties"]
    with pytest.raises(ValueError, match="save_intermediate_and_apply_diff"):
        YFProcessTEM.run(storage_context=storage(tmp_path, "process"),
                         input_data=f"file://{tmp_path}/nowhere/root.msgpack",
                         steps=[{"cull_negatives": {}}],
                         diff=f"file://{tmp_path}/nowhere/diff.msgpack")


# ── Step inputs in storage ───────────────────────────────────────────────────

def test_a_step_reads_its_input_from_storage(imported, tmp_path):
    """compute_misfit pointed at a synthetic in storage, in a fresh interpreter.
    memory:// stands in for the project's object store; the library opens only
    local paths, so the process type has to fetch it."""
    synthetic = f"{dataset_dir(imported)}/root.xyz"   # the data as its own synthetic
    script = ("import json, sys, fsspec\n"
              "from aem_processes.yf_processing_process import YFProcessTEM\n"
              "context, imported, synthetic = json.loads(sys.argv[1])\n"
              "with open(synthetic, 'rb') as src, fsspec.open('memory://inversion/root.xyz', 'wb') as dst:\n"
              "    dst.write(src.read())\n"
              "result = YFProcessTEM.run(storage_context=context, input_data=imported, steps=[\n"
              "    {'compute_misfit': {'result': 'memory://inversion/root.xyz'}}])\n"
              "print(json.dumps(result))\n")
    arguments = json.dumps([storage(tmp_path, "process"), imported, synthetic])
    env = dict(os.environ, PYTHONPATH=os.pathsep.join(p for p in sys.path if p))
    done = subprocess.run([sys.executable, "-c", script, arguments],
                          env=env, capture_output=True, text=True)
    assert done.returncode == 0, done.stderr[-2000:]

    output = json.loads(done.stdout.strip().splitlines()[-1])["outputs"]["processed_data"]
    misfit = XYZ(f"{dataset_dir(output)}/root.xyz").flightlines["resdata"]
    np.testing.assert_allclose(misfit, 0.0)   # measured against itself


def test_the_report_names_the_storage_url_not_the_copy(imported, tmp_path):
    """apply_manual_edits as a step, its diff in storage: applied, and recorded
    by its URL in the report and the processing history."""
    import fsspec

    local = write_editor_diff(tmp_path / "edits.msgpack", {(2, 3): 0}).split("file://", 1)[1]
    url = f"memory://{tmp_path.name}/edits.msgpack"
    with open(local, "rb") as src, fsspec.open(url, "wb") as dst:
        dst.write(src.read())
    result = YFProcessTEM.run(storage_context=storage(tmp_path, "process"), input_data=imported,
                              steps=[{"apply_manual_edits": {"diff": url}}])
    output_url = result["outputs"]["processed_data"]

    output, in_use = in_use_of(output_url)
    assert in_use[2, 3] == 0
    assert report(output_url)["steps"][-1]["params"]["diff"] == url
    history = json.loads(output.model_info["processing_history"])
    assert history[-1]["params"]["diff"] == url


def test_only_parameters_that_read_data_are_fetched():
    """A parameter that also takes a loaded object (an XYZ, a raster, vector
    geometry) reads data; a plain string is a value, and an output path is one."""
    from aem_processes.yf_processing_process import data_parameters
    from ymerflow_processing.pipeline import load_steps

    registered = load_steps("ymerflow.processing.filters")
    assert data_parameters(registered["compute_misfit"]) == ["result"]
    assert data_parameters(registered["apply_manual_edits"]) == ["diff"]
    assert data_parameters(registered["apply_terrain_model"]) == ["terrain"]
    assert data_parameters(registered["cull_near_infrastructure"]) == ["infrastructure"]
    assert data_parameters(registered["export_vector"]) == []          # path: where to write
    assert data_parameters(registered["apply_nominal_current"]) == []  # str | dict: column names


def test_an_output_path_in_storage_is_left_alone():
    """export_vector's path is where to write, so nothing is fetched for it."""
    from aem_processes.yf_processing_process import fetch_step_inputs
    from ymerflow_processing.pipeline import Pipeline, load_steps

    registered = load_steps("ymerflow.processing.filters")
    pipeline = Pipeline({"kind": "filters", "steps": [
        {"export_vector": {"path": "s3://nowhere/out.gpkg", "crs": "EPSG:32613"}}]})
    with contextlib.ExitStack() as held:
        assert fetch_step_inputs(pipeline, registered, {}, held) is registered
