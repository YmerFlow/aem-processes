"""Inversion process for electromagnetic data."""

import json
import fsspec
import libaarhusxyz
import libaarhusxyz.export.msgpack
import numpy as np
import swaggerspect
import simpeg
import simpeg.directives
from .utils import get_entry_points, load_system, localize_urls
from .dataset_utils import write_dataset, dataset_output_prefix
from .directives import ReportingDirective, SaveOutputEveryIteration
import swaggerspect.validate
import copy

try:
    import meerkat_monitor
except ImportError:
    meerkat_monitor = None

class Inversion:
    """Run 3D electromagnetic inversions (TEM data)."""

    # Fan-out capability (docs/plans/parallelization/03 §1 + 08; cleanup plan §2.1).
    # "either" means the whole-vs-per-part choice is a per-run process parameter
    # (`per_part`, below) whose DEFAULT is WHOLE — an existing inversion stays a single
    # whole-survey job (one root fragment, run() once, writing a root exactly as before)
    # unless the user opts into per-flightline fan-out. The ONE exception is driven by
    # the input shape, not the parameter: fed a GRIDDED input (grid-split's overlapping
    # cells carrying a per-part `gridding.bbox`, plan 07) the coordinator ALWAYS fans out
    # one fragment per cell regardless of the default — the spatially-constrained
    # inversion (SCI) flow, cells run in parallel (04) and reused per-cell on re-run (05);
    # see backend _should_fan_out. Split/merge are OPAQUE to the inversion type (SCI vs
    # LCI etc.): fragmentation only repartitions the soundings, it never branches on what
    # the inversion computes (plan 08 decision 5). There is NO new inversion mechanic
    # here — this is purely the generic either/parts-mode capability whose parts happen to
    # be cells (gridded) or flightlines.
    fragmentable = "either"

    @classmethod
    def system_schema(cls):
        return swaggerspect.swagger_to_json_schema(
            swaggerspect.get_apis("simpeg.static_instrument"),
            multi=False
        )
    
    @classmethod
    def schema(cls):
        """Return JSON Schema for inversion parameters.

        Dynamically generates schema from available inversion systems.
        """

        return {
            "type": "object",
            "title": "Invert TEM",
            "description": "Run a SimPEG-based 1D inversion of a processed airborne TEM dataset, "
                           "producing a layered resistivity model and synthetic response.",
            "properties": {
                "input_data": {
                    "type": "string",
                    "format": "uri",
                    "x-format": "dataset",
                    "x-target-mediatypes": [["application/x-aarhusxyz-data-msgpack"], ["application/x-aarhusxyz-msgpack"]],
                    "title": "Input Dataset",
                    "description": "Processed dataset to invert"
                },
                "system": cls.system_schema(),
                "save_iterations": {
                    "type": "boolean",
                    "default": False,
                    "description": "Save intermediate models and synthetic data for every inversion iteration"
                },
                # Per-run fan-out mode for the `either` capability (cleanup plan §2.1).
                # DEFAULT False ⟹ one whole-survey inversion (today's behaviour). True ⟹
                # fan out one inversion per input flightline part. This only affects
                # line-partitioned input: a GRIDDED input (grid-split cells) always fans
                # out per cell regardless (the SCI flow), decided by the coordinator from
                # the input manifest, not this flag. Lives in the params (hence the
                # content key), NOT the resource panel — it changes how many fragments
                # exist, which is a process-spec choice, not a concurrency knob.
                "per_part": {
                    "type": "boolean",
                    "default": False,
                    "title": "Invert each flightline separately",
                    "description": "Run a separate inversion per flightline (fan-out) "
                                   "instead of one whole-survey inversion. Gridded input "
                                   "(from grid-split) always inverts per cell regardless."
                }
            },
            "required": ["input_data", "system"],
            # Surfaced to the backend coordinator: "either" ⟹ the per-run `per_part`
            # param (default whole) decides line-partitioned fan-out, gridded input fans
            # out per cell regardless (plan 03/08, cleanup §2.1). See the ``fragmentable``
            # class attribute above and backend ``_should_fan_out``.
            "x-fragmentable": cls.fragmentable,
        }

    @classmethod
    def run(cls, storage_context=None, **kwargs):
        """Run inversion and write output datasets.

        Args:
            storage_context: Dict with process_id, storage_base, storage_kwargs
            **kwargs: Process parameters from schema

        Returns:
            Dict with status and outputs
        """
        print("Running inversion...")
        print(f"Parameters: {kwargs}")

        if not storage_context:
            raise ValueError("storage_context is required")

        process_id = storage_context['process_id']
        process_version = storage_context['version']
        storage_base = storage_context['storage_base']
        storage_kwargs = storage_context['storage_kwargs']

        # Fan-out (plan 03/08): the coordinator injects `part_path` (e.g.
        # "parts/cell_3_-1") and has already narrowed `input_data` to this one
        # part's data file. `part` is the part slug; when None (whole-dataset /
        # degenerate run) every output is written whole with a root, exactly as
        # before. Mirrors yf_processing_process's derivation.
        part_path = storage_context.get("part_path")
        part = (part_path.split("/", 1)[1]
                if part_path and part_path != "root" and "/" in part_path else None)
        # Fan-out store coordinates (plan 05 / cleanup §1): the fragment's content key and the
        # batch UUID locate this run's output under the content-addressed store
        # (fragments/{hash}/{batch_id}/…), and `fragment_outputs` is the dict the runner collects
        # each output's one-part manifest slice into, to write the single fragments/{hash}/info.json
        # commit marker. None in the whole-dataset case.
        fragment_hash = storage_context.get("fragment_hash")
        batch_id = storage_context.get("batch_id")
        fragment_outputs = storage_context.get("fragment_outputs")

        # Get input dataset URL
        input_data_url = kwargs.get('input_data')
        if not input_data_url:
            raise ValueError("input_data is required")

        # If this fragment's input part is a grid cell (plan 07), carry its
        # `gridding` block ({bbox, margin}) through to this cell's model output
        # part, so blend-join can detect gridded input and compute blend weights
        # (plan 08). The narrowed input_data is <datasetdir>/parts/<slug>.msgpack;
        # the cell's gridding lives in the input dataset's sibling info.json
        # manifest at <datasetdir>/info.json. Absent (line-partitioned input) → the
        # part simply has no gridding and downstream join concatenates (plan 06).
        # (line_id, xdist) — the join match key — needs NO handling here: it is a
        # plain flightlines column carried verbatim through the inversion
        # (libaarhusxyz `unfilter` deep-copies the full input flightlines into every
        # model/synthetic output, and `normalize` recomputes xdist only when absent),
        # so a sounding duplicated across cells keeps the identical pair in each.
        gridding = None
        if part is not None:
            parts_dir = input_data_url.rsplit("/", 1)[0]
            dataset_dir = parts_dir.rsplit("/", 1)[0]
            manifest_url = f"{dataset_dir}/info.json"
            try:
                with fsspec.open(manifest_url, "r", **storage_kwargs) as f:
                    in_manifest = json.load(f)
                gridding = (((in_manifest.get("parts") or {}).get(part) or {})
                            .get("gridding"))
            except FileNotFoundError:
                # A part input without a sibling manifest (not expected in the
                # gridded SCI flow) — nothing to carry; join will concatenate.
                gridding = None
            if gridding is not None:
                print(f"Carrying cell gridding through to model output: {gridding}")

        # Get system configuration
        system_config = kwargs.get('system', {})
        if not system_config:
            raise ValueError("system configuration is required")

        # Get save_iterations flag (now a top-level parameter)
        save_iterations = kwargs.get('save_iterations', False)

        # Transform system_config from swaggerspect format to load_system format
        # swaggerspect produces: {"system_name": {"param1": val1, ...}}
        # load_system expects: {"name": "system_name", "args": {"param1": val1, ...}}

        system_config = copy.deepcopy(system_config)
        swaggerspect.validate.GroupMergingValidator(
            cls.system_schema()
        ).validate(
            system_config
        )

        
        system_name, system_args = next(iter(system_config.items()))
        system_config = {"name": system_name, "args": system_args}

        # Track outputs
        outputs = {}
        iteration_datasets = []

        # Localize input data URL
        print(f"Loading input data from: {input_data_url}")
        with localize_urls({'input': input_data_url}, storage_kwargs) as localized:
            input_path = localized['input']

            xyz, gex = libaarhusxyz.export.msgpack.load(input_path, True)
            xyz.normalize(naming_standard="libaarhusxyz")

            print(f"Loading inversion system: {system_config.get('name')}")
            with load_system(system_config, storage_kwargs) as SystemClass:
                # Create enhanced system class with directives
                class PipelineSystem(SystemClass):
                    """System class with pipeline directives."""

                    def make_directives(self):
                        directives = SystemClass.make_directives(self)
                        directives += [ReportingDirective()]
                        if save_iterations:
                            directives += [SaveOutputEveryIteration(self, iteration_datasets)]
                        return directives

                CalibratedSystem = PipelineSystem.load_gex(gex)

                # Create inversion instance
                print("Creating inversion system...")
                inversion = CalibratedSystem(xyz)

                # Run inversion with resource monitoring
                print("Running inversion...")

                if meerkat_monitor is not None:
                    with meerkat_monitor.resource_monitor() as monitor:
                        monitor.start_logging()
                        try:
                            inversion.invert()
                        finally:
                            monitor.stop_logging()

                        try:
                            monitor_info = monitor.get_logs()
                            inversion_time = np.round(monitor_info.iloc[-1].elapsed_time / 60 / 60, 4)
                            print(f"Inversion time: {inversion_time} hours")
                        except (IndexError, Exception) as e:
                            print(f"Warning: could not retrieve monitor logs: {e}")
                            monitor_info = None
                else:
                    inversion.invert()
                    monitor_info = None

                # Collect output datasets
                print("Collecting results...")
                datasets = {
                    "processed": getattr(inversion, 'corrected', None),
                    "sparse_model": getattr(inversion, 'sparse', None),
                    "sparse_synthetic": getattr(inversion, 'sparsepred', None),
                    "smooth_model": getattr(inversion, 'l2', None),
                    "smooth_synthetic": getattr(inversion, 'l2pred', None),
                }
                for name, dataset in datasets.items():
                    if dataset is not None:
                        dataset.normalize(naming_standard="alc")

                # In fan-out the outputs are written as this ONE part (+ its atomic
                # marker carrying the cell gridding), no root; whole-dataset runs
                # write a root as before. The primary data-file URL leaf follows suit.
                leaf = f"parts/{part}.msgpack" if part is not None else "root.msgpack"

                # Write main datasets
                for name, dataset in datasets.items():
                    if dataset is not None:
                        print(f"Writing {name}...")
                        dataset_id = write_dataset(
                            dataset,
                            gex,
                            name,
                            process_id,
                            process_version,
                            storage_base,
                            storage_kwargs,
                            part=part,
                            gridding=gridding,
                            fragment_hash=fragment_hash,
                            batch_id=batch_id,
                            fragment_outputs=fragment_outputs,
                        )
                        outputs[name] = f"{dataset_output_prefix(storage_base, process_id, process_version, dataset_id, fragment_hash=fragment_hash, batch_id=batch_id)}/{leaf}"

                # Write iteration datasets if save_iterations was enabled
                for iter_data in iteration_datasets:
                    iter_num = iter_data['iter']

                    # Write model
                    model_name = f"intermediate_{iter_num}_model"
                    print(f"Writing {model_name}...")
                    model_id = write_dataset(
                        iter_data['model'],
                        gex,
                        model_name,
                        process_id,
                        process_version,
                        storage_base,
                        storage_kwargs,
                        part=part,
                        gridding=gridding,
                        fragment_hash=fragment_hash,
                        batch_id=batch_id,
                        fragment_outputs=fragment_outputs,
                    )
                    outputs[model_name] = f"{dataset_output_prefix(storage_base, process_id, process_version, model_id, fragment_hash=fragment_hash, batch_id=batch_id)}/{leaf}"

                    # Write synthetic
                    synthetic_name = f"intermediate_{iter_num}_synthetic"
                    print(f"Writing {synthetic_name}...")
                    synthetic_id = write_dataset(
                        iter_data['synthetic'],
                        gex,
                        synthetic_name,
                        process_id,
                        process_version,
                        storage_base,
                        storage_kwargs,
                        part=part,
                        gridding=gridding,
                        fragment_hash=fragment_hash,
                        batch_id=batch_id,
                        fragment_outputs=fragment_outputs,
                    )
                    outputs[synthetic_name] = f"{dataset_output_prefix(storage_base, process_id, process_version, synthetic_id, fragment_hash=fragment_hash, batch_id=batch_id)}/{leaf}"

                # Write monitor info if available. In fan-out, suffix the file with
                # the cell slug so parallel cell fragments (04) each write their own
                # monitoring CSV instead of clobbering one shared key.
                if monitor_info is not None:
                    monitor_leaf = f"monitor_info_{part}.csv" if part is not None else "monitor_info.csv"
                    monitor_url = f"{storage_base}/processes/{process_id}/{monitor_leaf}"
                    print(f"Writing resource monitoring data to: {monitor_url}")
                    with fsspec.open(monitor_url, 'w', **storage_kwargs) as f:
                        monitor_info.to_csv(f)

                print("Inversion complete")
                return {"status": "success", "outputs": outputs}
