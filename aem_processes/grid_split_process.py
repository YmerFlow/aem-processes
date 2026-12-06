"""Grid-split: repartition a survey into overlapping UTM-aligned square cells.

``grid-split`` takes one AEM/XYZ survey and rewrites its soundings as a **rootless
gridded dataset** whose parts are **overlapping square grid cells** (rather than
flightlines). A fragmentable spatially-constrained inversion (plan 08) then maps
one fragment per cell in parallel, and blend-join (plan 08) reconciles the
overlaps back into a whole survey. This module is the SPLIT only — no blend, no
whole-survey reconstruction.

Grid-split is a **whole-survey, non-fragmentable** process (``x-fragmentable:
"whole"``): it must see every sounding's position to place it, so the coordinator
runs it as a single whole-dataset job (one ``root`` fragment, ``part_path`` None),
reading the whole input — all parts, if the input is itself rootless, via its
``info.json`` manifest (plan 03) — in a single pass. It writes many cell part files
and ONE complete rootless ``info.json`` (parts-only, no root); the backend's
ordinary whole-run output collection (``_create_outputs``) reads that manifest
directly, so there is no execution-layer change.

The grid (see docs/plans/parallelization/architecture/grid-split.md):

* **Cell size** ``S`` (CRS units), a user-chosen square.
* **Alignment** to the UTM zone origin, NO origin offset: a sounding at projected
  ``(x, y)`` has core cell ``(i, j) = (floor(x/S), floor(y/S))`` and cell
  ``(i, j)``'s **core bbox** is ``[i·S, (i+1)·S] × [j·S, (j+1)·S]``.
* **Which cells exist:** a cell is emitted iff ≥1 sounding has its position in its
  core bbox — no empty cells.
* **Membership and margin:** each cell part holds the soundings within **core ∪
  margin**, the core bbox expanded by a symmetric halo of distance ``d`` on all
  sides. A sounding in an overlap therefore appears in more than one cell part,
  carrying the **same ``(line_id, xdist)``** in each (carried through UNCHANGED —
  never recomputed — so the overlap duplicates stay bit-identical and blend-join
  matches them exactly). ``d`` must be ≥ the inversion's lateral-constraint range;
  matching it is the user's responsibility — the split does not read inversion
  settings.
* **Recorded per cell:** ``parts.<cell>.gridding = {bbox: [x0,y0,x1,y1], margin:
  d}`` — ``bbox`` is the core bbox (dataset CRS) the blend uses; ``margin`` is
  provenance. A pure split↔join contract that rides the generic manifest through
  as a plain leaf.
"""

import json

import fsspec
import numpy as np
import libaarhusxyz.export.msgpack
from libaarhusxyz import XYZ

from .dataset_utils import DatasetWriter
from .utils import localize_urls


def _filter_xyz(xyz, mask):
    """A new XYZ holding only the soundings where ``mask`` (a boolean array over
    rows) is True.

    Mirrors :meth:`XYZ.split_by_line`'s per-line slicing: the same rows of
    ``flightlines`` and of every ``layer_data`` frame, reset to a clean index.
    Every column is carried through UNCHANGED — in particular ``line_id`` and
    ``xdist``, the join match key, are never recomputed or renumbered, so a
    sounding duplicated into several cells keeps the same pair in each. ``mask``
    is positional, so ``xyz``'s frames must share a clean 0..N-1 index (the caller
    resets them once on the merged survey before masking).
    """
    model = dict(xyz.model_dict)
    model["model_info"] = dict(xyz.model_info)
    model["flightlines"] = xyz.flightlines[mask].reset_index(drop=True)
    model["layer_data"] = {key: frame[mask].reset_index(drop=True)
                           for key, frame in xyz.layer_data.items()}
    return XYZ(model)


class GridSplit:
    """Repartition an AEM/XYZ survey into an overlapping gridded rootless dataset."""

    output_name = "gridded_data"

    @classmethod
    def schema(cls):
        return {
            "type": "object",
            "title": "Grid-split Survey",
            "description": (
                "Repartition an AEM/XYZ survey's soundings into overlapping, "
                "UTM-aligned square grid cells, writing a rootless gridded dataset "
                "(one part per cell, no whole-survey root). Each cell records its "
                "core bounding box so a fragmentable spatially-constrained inversion "
                "can run one parallel fragment per cell and a later blend-join can "
                "reconcile the overlaps. The per-sounding (line_id, xdist) match key "
                "is carried through unchanged."),
            "properties": {
                "input_data": {
                    "type": "string",
                    "format": "uri",
                    "x-format": "dataset",
                    # Accepted input mimetypes (decision 5): XYZ data and model
                    # msgpack (+ the legacy pre-split "mixed" msgpack). A non-XYZ
                    # dataset simply has no process that accepts it — handled by the
                    # generic input-mimetype matching, not a bespoke rejection path.
                    "x-target-mediatypes": [
                        ["application/x-aarhusxyz-data-msgpack"],
                        ["application/x-aarhusxyz-model-msgpack"],
                        ["application/x-aarhusxyz-msgpack"],
                    ],
                    "title": "Input Dataset",
                    "description": "An AEM/XYZ survey (rooted or rootless) to repartition into grid cells",
                },
                "cell_size": {
                    "type": "number",
                    "exclusiveMinimum": 0,
                    "title": "Cell size S (CRS units)",
                    "description": (
                        "Side length of each square grid cell, in the dataset's own "
                        "CRS units (metres for a UTM survey). Cells are aligned to the "
                        "UTM zone origin at whole multiples of S."),
                },
                "margin": {
                    "type": "number",
                    "minimum": 0,
                    "title": "Margin / halo d (CRS units)",
                    "description": (
                        "Symmetric halo distance added around each cell's core bbox on "
                        "all sides. Must be >= the inversion's lateral-constraint range "
                        "(your responsibility — the split does not read inversion "
                        "settings). Soundings in the halo appear in more than one cell."),
                },
            },
            "required": ["input_data", "cell_size", "margin"],
            # Whole-survey: must see every sounding's position, so it never fans out.
            "x-fragmentable": "whole",
        }

    @classmethod
    def run(cls, storage_context=None, **kwargs):
        print("Running Grid-split...")
        print(f"Parameters: {kwargs}")

        if not storage_context:
            raise ValueError("storage_context is required")
        process_id = storage_context["process_id"]
        process_version = storage_context["version"]
        storage_base = storage_context["storage_base"]
        storage_kwargs = storage_context["storage_kwargs"]

        input_data = kwargs.get("input_data")
        if not input_data:
            raise ValueError("input_data is required")
        cell_size = kwargs.get("cell_size")
        margin = kwargs.get("margin")
        if cell_size is None or margin is None:
            raise ValueError("cell_size and margin are required")
        S = float(cell_size)
        d = float(margin)
        if S <= 0:
            raise ValueError(f"cell_size must be > 0, got {S}")
        if d < 0:
            raise ValueError(f"margin must be >= 0, got {d}")

        # Read the whole input: its info.json manifest (rootless-datasets.md). For a
        # whole run it arrives unchanged, so enumerate the parts and read each part's
        # primary data file; a rooted input with no parts falls back to its root data
        # file. Same shape as join (plan 06).
        print(f"Reading input manifest: {input_data}")
        with fsspec.open(input_data, "r", **storage_kwargs) as f:
            manifest = json.load(f)
        mime_type = manifest.get("mime_type")
        parts = manifest.get("parts") or {}
        if parts:
            data_urls = {slug: (part.get("files") or {}).get(mime_type)
                         for slug, part in parts.items()}
            missing = [slug for slug, url in data_urls.items() if not url]
            if missing:
                raise ValueError(
                    f"Input manifest parts have no {mime_type!r} data file: {missing}")
        else:
            root_url = (manifest.get("files") or {}).get(mime_type)
            if not root_url:
                raise ValueError(
                    "Input dataset has neither parts nor a root data file to grid-split")
            data_urls = {"root": root_url}

        print(f"Loading {len(data_urls)} part(s) and merging into one survey...")
        with localize_urls(data_urls, storage_kwargs) as local:
            xyzs = []
            gex = None
            for slug in data_urls:
                xyz, part_gex = libaarhusxyz.export.msgpack.load(local[slug], True)
                xyzs.append(xyz)
                if gex is None:
                    gex = part_gex
        if gex is None:
            raise ValueError("The input dataset carries no system description (GEX)")

        # One whole-survey frame. XYZ(*xyzs) concatenates the parts' flightlines and
        # layer_data (union of columns) — the lossless multi-XYZ merge join uses.
        merged = XYZ(*xyzs)
        # Reset to a clean 0..N-1 index so the per-cell boolean masks below slice
        # flightlines and every layer_data frame positionally and consistently.
        merged.flightlines = merged.flightlines.reset_index(drop=True)
        merged.layer_data = {key: frame.reset_index(drop=True)
                             for key, frame in merged.layer_data.items()}

        # (line_id, xdist) is the join match key, already in the data. If xdist is
        # absent, derive it deterministically HERE — once, on the whole survey,
        # before any split — so every cell carries the identical value (per-line
        # cumulative downline distance; see libaarhusxyz.normalizer.calculate_xdist).
        if "xdist" not in merged.flightlines.columns:
            print("Input carries no xdist; deriving it per flightline before splitting")
            merged.calculate_xdist()

        # Grid on projected (x, y) in the dataset's own CRS (assumed present).
        projection = merged.model_info.get("projection")
        if projection is None:
            raise ValueError(
                "Input dataset carries no projection/CRS (model_info['projection']); "
                "grid-split grids on projected (x, y) and cannot place soundings without it")
        xcol = merged.x_column
        ycol = merged.y_column
        if xcol is None or ycol is None:
            raise ValueError("Input dataset has no x/y position columns to grid on")

        fl = merged.flightlines
        x = np.asarray(fl[xcol].values, dtype=float)
        y = np.asarray(fl[ycol].values, dtype=float)
        n_total = len(x)
        # A sounding with no finite position belongs to no cell: it is excluded from
        # core-cell discovery, and the membership comparisons below are False for NaN,
        # so it lands in no cell part (never silently mis-placed).
        valid = np.isfinite(x) & np.isfinite(y)

        # Core cell (i, j) = (floor(x/S), floor(y/S)); the set of cells that have at
        # least one CORE sounding is exactly the set of cells to emit (no empty cells).
        ci = np.floor(x[valid] / S).astype(np.int64)
        cj = np.floor(y[valid] / S).astype(np.int64)
        cells = sorted(set(zip(ci.tolist(), cj.tolist())))
        print(f"{n_total} soundings ({int(valid.sum())} positioned) → "
              f"{len(cells)} non-empty cell(s) at S={S}, margin d={d} "
              f"(CRS {projection})")
        if not cells:
            raise ValueError("No soundings with a finite position; nothing to grid")

        def cell_fragments():
            # Yield one cell at a time so only one filtered copy is held in memory.
            for i, j in cells:
                x0, y0, x1, y1 = i * S, j * S, (i + 1) * S, (j + 1) * S
                # Membership = core ∪ margin: the core bbox expanded by d on all sides
                # (an axis-aligned rectangle; decision 2). NaN positions compare False.
                mask = ((x >= x0 - d) & (x <= x1 + d)
                        & (y >= y0 - d) & (y <= y1 + d))
                cell_xyz = _filter_xyz(merged, mask)
                slug = f"cell_{i}_{j}"
                # gridding.bbox is the CORE bbox only (margin excluded); gridding.margin
                # records the halo as provenance. This rides into parts.<cell>.gridding.
                gridding = {"bbox": [x0, y0, x1, y1], "margin": d}
                yield slug, cell_xyz, gridding

        writer = DatasetWriter(
            merged, gex, cls.output_name, process_id, process_version,
            storage_base, storage_kwargs)
        dataset_id = writer.write_gridded(cell_fragments())

        # Rootless output: no root file. Return the dataset's info.json manifest URL —
        # the uniform reference for a rootless dataset (rootless-datasets.md). The
        # backend records the dataset itself by scanning datasets/*/info.json
        # (_create_outputs), so this is the canonical handle on the output.
        outputs = {
            cls.output_name: (
                f"{storage_base}/processes/{process_id}/{process_version}"
                f"/datasets/{dataset_id}/info.json")
        }
        print(f"Grid-split complete: {len(cells)} cell(s) in dataset {dataset_id}")
        return {"status": "success", "outputs": outputs}
