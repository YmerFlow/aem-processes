"""Join a rootless dataset into a rooted, line-partitioned one.

A fragmentable process (plan 03) emits a **rootless** dataset: one part per
flightline, no ``root.*`` files, so its derived ``url`` is null and it can be
neither exported nor fed to a non-fragmented whole-survey consumer. ``join`` is
the one process that writes a real whole-survey ``root.*``, closing that gap.

``join`` auto-selects between two branches by the shape of its input (detected from
the manifest alone — plan 08 decision 1):

* **Concatenation** (plan 06), when the input parts are non-overlapping line parts
  (no per-part ``gridding`` block): the whole survey is a trivial concatenation.
  ``join`` reads every part, merges them into one ``libaarhusxyz.XYZ`` with the
  library's multi-XYZ merge constructor (the Python analogue of the frontend
  ``_mergeXYZObjects``), and writes **only** the new ``root.*`` files. Its
  ``info.json`` lists the new root in ``files`` and **copies the input manifest's
  ``parts`` map verbatim** — the line parts are unchanged, so they are referenced,
  not re-serialised, keeping part-URL stability for per-line consumers.

* **Blend** (plan 08, :meth:`Join._run_blend`, see
  docs/plans/parallelization/architecture/join.md), when the parts are overlapping
  grid cells (each carrying a ``gridding`` block from grid-split, plan 07): a sounding
  in a cell overlap was inverted once per cell, so ``join`` reconciles the duplicates
  — matched by ``(line_id, xdist)`` — into one whole survey by a separable-bilinear,
  NaN-renormalised, **log-linear** weighted average, then re-partitions by flightline
  via the ordinary ``DatasetWriter.write()``. Same output shape as the concat path.

``join`` is a **whole-survey process** — it reads all parts — so it is **not
fragmentable** (``x-fragmentable: "whole"``): the coordinator runs it as one
single-fragment whole-dataset job (``part_path`` is ``None``), the existing
non-fan-out path. A dataset input is referenced by its ``info.json`` manifest URL
(rootless-datasets.md "The url field"), which for a whole run arrives in
``input_data`` unchanged (no narrowing).
"""

import json

import fsspec
import numpy as np
import pandas as pd
import libaarhusxyz.export.msgpack
from libaarhusxyz import XYZ

from .dataset_utils import DatasetWriter
from .utils import localize_urls


# Floor on a cell's blend weight. A sole contributor (a sounding in exactly one
# cell) must pass through exactly even if its separable-bilinear weight evaluates
# to 0 at a membership edge: a tiny positive floor keeps the per-column weight sum
# strictly positive (no 0/0) while staying negligible against any real neighbour's
# weight (up to 1), so a genuine two-cell blend is unaffected. See join.md.
_WEIGHT_FLOOR = 1e-12


def _axis_weight(coord, lo, hi, d):
    """The 1-D separable-bilinear ramp for a cell on one axis (join.md "Weights").

    ``coord`` are the soundings' positions on this axis (CRS units); ``[lo, hi]`` is
    the cell's **core** bbox extent on this axis (``gridding.bbox``); ``d`` is the
    margin. A sounding deep in the cell's exclusive core (≥ ``d`` inside both core
    edges) has weight 1; through the 2·``d``-wide overlap band straddling a shared
    core boundary the weight ramps **linearly** from 1 (at this cell's exclusive-core
    onset, ``d`` inside the boundary) to 0 (at the membership edge, ``d`` past it),
    passing through 0.5 exactly on the boundary — so a neighbour's complementary ramp
    meets it there and the normalised blend is seamless and symmetric. Outside the
    membership the weight is 0. ``min`` of the two edge ramps handles a sounding near
    either core edge (and degrades gracefully if ``S < 2d`` so the bands meet).

    With ``d == 0`` (hard cells, no overlap) membership == core, so the weight is 1
    inside ``[lo, hi]`` and 0 outside — a plain indicator, no ramp.
    """
    coord = np.asarray(coord, dtype=float)
    if d <= 0:
        return ((coord >= lo) & (coord <= hi)).astype(float)
    left = (coord - (lo - d)) / (2.0 * d)    # 0 at lo-d  → 1 at lo+d
    right = ((hi + d) - coord) / (2.0 * d)   # 1 at hi-d  → 0 at hi+d
    return np.clip(np.minimum(left, right), 0.0, 1.0)


def _finalize(W, WV, WLOGV, CNT, NONPOS):
    """Reduce accumulators to the blended value per output row/cell (join.md).

    Where there is ≥1 finite contributor and **all** of them are strictly positive,
    the result is the **log-linear** weighted average ``exp(Σ w·log v / Σ w)`` — a
    linear interpolation in log space, the right space for geophysical quantities
    spanning orders of magnitude (resistivity, dbdt). Where a finite contributor is
    non-positive (``log`` undefined — a measured elevation, a signed misfit, a zero
    count, …) the result falls back to the **linear** weighted average ``Σ w·v / Σ w``
    over the finite contributors, so such columns — identical across cells — still pass
    through unchanged (a weighted mean of equal values is that value). With no finite
    contributor at all the result is ``NaN``. Dividing by the accumulated weight sum IS
    the normalisation across contributing cells and the renormalisation over survivors
    after NaN exclusion. Works identically for 1-D (flightline column) and 2-D (layer
    table) accumulators.
    """
    has = CNT > 0
    use_log = has & (NONPOS == 0)
    use_lin = has & (NONPOS > 0)
    out = np.full(W.shape, np.nan)
    with np.errstate(divide="ignore", invalid="ignore"):
        out[use_log] = np.exp(WLOGV[use_log] / W[use_log])
        out[use_lin] = WV[use_lin] / W[use_lin]
    return out


class Join:
    """Concatenate (line-partitioned) or blend (gridded) a rootless dataset into a rooted one."""

    output_name = "joined_data"

    @classmethod
    def schema(cls):
        return {
            "type": "object",
            "title": "Join Survey",
            "description": (
                "Assemble a rootless dataset (the per-flightline output of a "
                "fragmentable processing step) into a normal rooted, "
                "line-partitioned dataset — the whole-survey file needed to "
                "export or to feed a non-fragmented whole-survey process. "
                "Non-overlapping line parts are concatenated unchanged; overlapping "
                "grid cells (from grid-split) are blended by a log-linear weighted "
                "average of the duplicated soundings. Either way the output is a "
                "rooted, line-partitioned survey."),
            "properties": {
                "input_data": {
                    "type": "string",
                    "format": "uri",
                    "x-format": "dataset",
                    "x-target-mediatypes": [
                        ["application/x-aarhusxyz-data-msgpack"],
                        ["application/x-aarhusxyz-model-msgpack"],
                        ["application/x-aarhusxyz-msgpack"],
                    ],
                    "title": "Input Dataset",
                    "description": "A rootless (or rooted) line-partitioned AEM dataset to assemble",
                },
            },
            "required": ["input_data"],
            # Whole-survey: reads all parts, never fans out (plan 06).
            "x-fragmentable": "whole",
        }

    @classmethod
    def run(cls, storage_context=None, **kwargs):
        print("Running Join...")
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

        # The dataset input is its info.json manifest URL (rootless-datasets.md).
        # For a whole (non-fan-out) run it arrives unchanged, so read the manifest
        # directly to enumerate the parts.
        print(f"Reading input manifest: {input_data}")
        with fsspec.open(input_data, "r", **storage_kwargs) as f:
            manifest = json.load(f)

        mime_type = manifest.get("mime_type")
        parts = manifest.get("parts") or {}

        # Branch auto-selection (plan 08 decision 1): parts carrying a per-part
        # `gridding` block came from grid-split (overlapping cells), so BLEND; parts
        # without it are non-overlapping line parts, so CONCATENATE (plan 06). The
        # input comes from a single splitter, so the two shapes never mix. Detect on
        # the manifest alone — self-describing, no separate flag.
        gridded = [slug for slug, p in parts.items()
                   if isinstance(p, dict) and (p.get("gridding") or {}).get("bbox")]
        if gridded:
            if len(gridded) != len(parts):
                raise ValueError(
                    "Mixed gridded/non-gridded parts in one input is undefined "
                    f"({len(gridded)}/{len(parts)} carry gridding.bbox)")
            return cls._run_blend(
                parts, mime_type,
                process_id, process_version, storage_base, storage_kwargs)

        # Each part's primary (msgpack) data-file URL, by its manifest mime_type.
        # A degenerate input with no parts (a line-less / single-flightline, hence
        # already-rooted dataset) falls back to its root data file, so join still
        # produces a valid rooted output (a no-op-shaped pass — plan 06 validation 5).
        if parts:
            part_urls = {slug: (part.get("files") or {}).get(mime_type)
                         for slug, part in parts.items()}
            missing = [slug for slug, url in part_urls.items() if not url]
            if missing:
                raise ValueError(
                    f"Input manifest parts have no {mime_type!r} data file: {missing}")
            data_urls = {slug: url for slug, url in part_urls.items()}
        else:
            root_url = (manifest.get("files") or {}).get(mime_type)
            if not root_url:
                raise ValueError(
                    "Input dataset has neither parts nor a root data file to join")
            data_urls = {"root": root_url}

        print(f"Joining {len(data_urls)} part(s) into one whole survey...")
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

        # The library's multi-XYZ merge constructor concatenates the parts'
        # flightlines and layer_data (union of columns), the Python analogue of the
        # frontend XYZ merge. The parts are non-overlapping line parts, so this is a
        # lossless concatenation — no blending (plan 08).
        merged = XYZ(*xyzs)

        # Write ONLY the root (write_root), then an info.json whose files map is the
        # new root and whose parts map copies the input manifest's parts VERBATIM
        # (decision 1 — link, don't re-serialise; the line parts are unchanged). This
        # is deliberately NOT the full write()/write_dataset, which would needlessly
        # re-split and rewrite every part.
        writer = DatasetWriter(
            merged, gex, cls.output_name, process_id, process_version,
            storage_base, storage_kwargs)
        files = writer.write_root()
        writer.write_info(files, parts)
        dataset_id = writer.dataset_id

        outputs = {
            cls.output_name: (
                f"{storage_base}/processes/{process_id}/{process_version}"
                f"/datasets/{dataset_id}/root.msgpack")
        }
        print("Join complete")
        return {"status": "success", "outputs": outputs}

    # ── blend branch (plan 08, join.md "Blending overlapping parts") ────────────
    @staticmethod
    def _capture_schema(xyz, lid_col):
        """The output schema captured from the first cell (uniform across cells).

        flightlines columns are split into numeric (blended) and passthrough
        (non-numeric — e.g. string line names / timestamps — taken verbatim from
        the first cell to touch each sounding; identical across cells by
        construction). ``layers`` maps each layer-table name to its column list.
        ``model_dict`` keeps the non-data keys to rebuild the whole XYZ; the heavy
        flightlines/layer_data entries are dropped (re-supplied, blended, at
        assembly) so the first cell's frames aren't pinned in memory across the run.
        """
        fl = xyz.flightlines
        numeric = [c for c in fl.columns if pd.api.types.is_numeric_dtype(fl[c].dtype)]
        passthrough = [c for c in fl.columns if c not in numeric]
        base = dict(xyz.model_dict)
        base.pop("flightlines", None)
        base.pop("layer_data", None)
        return {
            "fl_order": list(fl.columns),
            "fl_numeric": numeric,
            "fl_passthrough": passthrough,
            "layers": {name: list(frame.columns) for name, frame in xyz.layer_data.items()},
            "xcol": xyz.x_column,
            "ycol": xyz.y_column,
            "lid_col": lid_col,
            "model_dict": base,
            "model_info": dict(xyz.model_info),
        }

    @staticmethod
    def _accumulate(acc, rows, v, w):
        """Scatter-add one cell's contributions for one column/layer-table into ``acc``.

        ``acc`` is ``(W, WV, WLOGV, CNT, NONPOS)`` of output-sized arrays (1-D for a
        flightlines column, 2-D ``(n, L)`` for a layer table); ``v`` is this cell's
        values (``(m,)`` or ``(m, L)``), ``w`` its per-sounding weights ``(m,)``,
        ``rows`` the soundings' global row indices. For the log-linear average we
        accumulate, over the FINITE contributors, the weight sum ``W`` and
        ``WV = Σ w·v`` (linear fallback), and over the strictly-POSITIVE contributors
        ``WLOGV = Σ w·log v``; ``CNT`` counts finite contributors and ``NONPOS`` counts
        finite-but-non-positive ones. A non-finite (NaN/inf) contributor is excluded
        from every sum, so weights renormalise over the survivors automatically
        (join.md "always blend / NaN"). Non-positive (≤0) values, where ``log`` is
        undefined, are kept for the linear fallback but excluded from ``WLOGV`` and
        flagged in ``NONPOS`` (see :func:`_finalize`).
        """
        W, WV, WLOGV, CNT, NONPOS = acc
        finite = np.isfinite(v)
        pos = finite & (v > 0)
        nonpos = finite & (v <= 0)
        if v.ndim == 1:
            np.add.at(W, rows[finite], w[finite])
            np.add.at(WV, rows[finite], (w * v)[finite])
            np.add.at(WLOGV, rows[pos], (w * np.log(np.where(pos, v, 1.0)))[pos])
            np.add.at(CNT, rows[finite], 1.0)
            np.add.at(NONPOS, rows[nonpos], 1.0)
        else:
            wmat = w[:, None]
            np.add.at(W, rows, np.where(finite, wmat, 0.0))
            np.add.at(WV, rows, np.where(finite, wmat * v, 0.0))
            np.add.at(WLOGV, rows, np.where(pos, wmat * np.log(np.where(pos, v, 1.0)), 0.0))
            np.add.at(CNT, rows, finite.astype(float))
            np.add.at(NONPOS, rows, nonpos.astype(float))

    @classmethod
    def _run_blend(cls, parts, mime_type,
                   process_id, process_version, storage_base, storage_kwargs):
        """Blend overlapping gridded cell parts into one whole, line-partitioned survey.

        Gather every cell's row for each ``(line_id, xdist)`` sounding, take the
        **separable-bilinear, NaN-renormalised, log-linear weighted average** of every
        column across the contributing cells (join.md), assemble ONE whole
        ``libaarhusxyz.XYZ`` and write it through the ordinary rooted, line-partitioned
        ``DatasetWriter.write()`` — the same output shape as the concat path (06), so
        the grid partitioning is purely an inversion-compute detour.

        Works CELL-BY-CELL (one cell resident at a time beside output-sized
        accumulators), so RAM is O(cell size + output) and CPU is O(cell size ×
        n_cells) = linear in the survey (plan 08 decision 3). Non-fragmentable: join
        reads all parts in one pod.
        """
        print(f"Gridded input: blending {len(parts)} overlapping cell(s)...")

        cell_urls, cell_bbox, cell_margin = {}, {}, {}
        for slug, p in parts.items():
            g = p.get("gridding") or {}
            bbox = g.get("bbox")
            url = (p.get("files") or {}).get(mime_type)
            if not bbox or len(bbox) != 4:
                raise ValueError(f"Cell {slug!r} has no 4-element gridding.bbox")
            if not url:
                raise ValueError(f"Cell {slug!r} has no {mime_type!r} data file")
            cell_urls[slug] = url
            cell_bbox[slug] = [float(c) for c in bbox]
            cell_margin[slug] = float(g.get("margin") or 0.0)

        with localize_urls(cell_urls, storage_kwargs) as local:
            slugs = list(cell_urls)

            # ── Pass 1: build the global sounding index + capture the output schema ──
            key_row, keys = {}, []
            schema, gex = None, None
            for slug in slugs:
                xyz, part_gex = libaarhusxyz.export.msgpack.load(local[slug], True)
                if gex is None:
                    gex = part_gex
                lid_col = xyz.line_id_column
                if lid_col is None:
                    raise ValueError(f"Cell {slug!r} has no line_id column to match soundings on")
                fl = xyz.flightlines
                if "xdist" not in fl.columns:
                    raise ValueError(f"Cell {slug!r} has no xdist column to match soundings on")
                for a, b in zip(fl[lid_col].tolist(), fl["xdist"].tolist()):
                    k = (a, b)
                    if k not in key_row:
                        key_row[k] = len(keys)
                        keys.append(k)
                if schema is None:
                    schema = cls._capture_schema(xyz, lid_col)
            if gex is None:
                raise ValueError("The input dataset carries no system description (GEX)")

            n = len(keys)
            lid_col = schema["lid_col"]
            xcol, ycol = schema["xcol"], schema["ycol"]
            all_cols = set(schema["fl_order"])
            print(f"{n} unique sounding(s) over {len(slugs)} cell(s); blending "
                  f"{len(schema['fl_numeric'])} numeric + {len(schema['fl_passthrough'])} "
                  f"passthrough flightline column(s), {len(schema['layers'])} layer table(s)")

            # ── accumulators (output-sized) ──
            def acc1d():
                return [np.zeros(n) for _ in range(5)]   # W, WV, WLOGV, CNT, NONPOS

            def acc2d(L):
                return [np.zeros((n, L)) for _ in range(5)]

            fl_acc = {c: acc1d() for c in schema["fl_numeric"]}
            layer_acc = {name: acc2d(len(cols)) for name, cols in schema["layers"].items()}
            pass_arr = {c: np.empty(n, dtype=object) for c in schema["fl_passthrough"]}
            pass_filled = np.zeros(n, dtype=bool)

            # ── Pass 2: blend cell by cell ──
            for slug in slugs:
                xyz, _ = libaarhusxyz.export.msgpack.load(local[slug], True)
                fl = xyz.flightlines
                if set(fl.columns) != all_cols:
                    raise ValueError(
                        f"Cell {slug!r} has flightline columns differing from the first "
                        f"cell's; gridded cells must share one schema")

                rows = np.fromiter(
                    (key_row[(a, b)] for a, b in zip(fl[lid_col].tolist(), fl["xdist"].tolist())),
                    dtype=np.int64, count=len(fl))

                # Separable-bilinear weight per sounding from this cell's core bbox.
                x0, y0, x1, y1 = cell_bbox[slug]
                d = cell_margin[slug]
                xs = fl[xcol].to_numpy(dtype=float)
                ys = fl[ycol].to_numpy(dtype=float)
                w = np.maximum(_axis_weight(xs, x0, x1, d) * _axis_weight(ys, y0, y1, d),
                               _WEIGHT_FLOOR)

                # Passthrough columns: first cell to reach each sounding wins.
                local_new = ~pass_filled[rows]
                if local_new.any():
                    tr = rows[local_new]
                    for c in schema["fl_passthrough"]:
                        pass_arr[c][tr] = fl[c].to_numpy(dtype=object)[local_new]
                    pass_filled[tr] = True

                for c in schema["fl_numeric"]:
                    cls._accumulate(fl_acc[c], rows, fl[c].to_numpy(dtype=float), w)
                for name, cols in schema["layers"].items():
                    frame = xyz.layer_data[name]
                    if list(frame.columns) != cols:
                        raise ValueError(
                            f"Cell {slug!r} layer table {name!r} differs in shape from the "
                            f"first cell's; gridded cells must share one schema")
                    cls._accumulate(layer_acc[name], rows, frame.to_numpy(dtype=float), w)

            # ── finalize: assemble one whole XYZ ──
            lid_vals = np.array([k[0] for k in keys], dtype=object)
            xdist_vals = np.array([k[1] for k in keys], dtype=float)
            fl_cols = {}
            for c in schema["fl_numeric"]:
                fl_cols[c] = _finalize(*fl_acc[c])
            for c in schema["fl_passthrough"]:
                fl_cols[c] = pass_arr[c]
            # The match key is authoritative — set it from the key itself, not the
            # (identical) blended copy, so it is exactly the value every cell carried.
            fl_cols[lid_col] = lid_vals
            fl_cols["xdist"] = xdist_vals
            flightlines = pd.DataFrame({c: fl_cols[c] for c in schema["fl_order"]})

            layer_data = {name: pd.DataFrame(_finalize(*layer_acc[name]), columns=cols)
                          for name, cols in schema["layers"].items()}

            model = dict(schema["model_dict"])
            model["model_info"] = dict(schema["model_info"])
            model["flightlines"] = flightlines
            model["layer_data"] = layer_data
            merged = XYZ(model)

        # Uniform rooted, line-partitioned output (same as the concat path): the full
        # write() re-splits the blended whole by flightline and writes the root.
        writer = DatasetWriter(
            merged, gex, cls.output_name, process_id, process_version,
            storage_base, storage_kwargs)
        dataset_id = writer.write()

        outputs = {
            cls.output_name: (
                f"{storage_base}/processes/{process_id}/{process_version}"
                f"/datasets/{dataset_id}/root.msgpack")
        }
        print(f"Blend-join complete: {n} sounding(s) → dataset {dataset_id}")
        return {"status": "success", "outputs": outputs}
