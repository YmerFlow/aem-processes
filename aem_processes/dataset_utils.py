"""Utility functions for writing and managing datasets.

`DatasetWriter` serialises one normalized XYZ model to storage in every
supported format — msgpack, GeoJSON, Aarhus XYZ text, GEX, stats.json, VTK/GLB
— for the root and for each flight line, then writes an ``info.json`` index.
Each write step is its own method so a subclass can override or wrap exactly
one of them (e.g. the model-comparison process overrides ``write_stats`` to add
correlation and above-DOI variants) without reimplementing the rest.

``write_dataset`` is the thin function form every existing process type calls.
"""

import uuid
import json
import io
import fsspec
import slugify
from libaarhusxyz.normalizer import default_name_mapper
from .stats import compute_xyz_stats, STATS_MIME

# Namespace for deterministic (uuid5) output-dataset ids in fan-out / fragment mode.
# A fragmentable version fans out into one pod call per input part; every call that
# contributes a part to the SAME output dataset must agree on that dataset's id so
# all their parts land in one `datasets/{id}/` dir and the backend merges their
# markers into one info.json (see docs/plans/parallelization/03-...). The id is
# therefore derived deterministically from (process_id, version, output name) — the
# tuple shared by all fragments of one output — rather than minted randomly per call,
# so the process (not the backend) still owns dataset identity with no coordination.
# A real, generated namespace UUID (CLAUDE.md rule 10), used exactly like uuid.NAMESPACE_DNS.
_FRAGMENT_DATASET_NS = uuid.UUID("5df2589f-c27c-4084-b863-a03abd7a7dfd")


def fragment_dataset_id(process_id, process_version, dataset_name):
    """The deterministic output-dataset id shared by every fragment of one output."""
    return str(uuid.uuid5(_FRAGMENT_DATASET_NS,
                          f"{process_id}/{process_version}/{dataset_name}"))

# The distinct main mime type for an xyz DIFF (a sparse in-use edit set), the third
# sibling of the two dataset msgpack mimes assigned below (…-model-msgpack /
# …-data-msgpack). Introduced by subplan 09 so a manual-edit "parts dataset" — one diff
# part per edited flightline — has its OWN mime, separate from models and data (the old
# `application/x-geophysics-xyz-model` url-media-type conflated diff and model, so a
# dataset selector could not tell an edit dataset apart from a resistivity model). The
# edit dataset's `info.json` carries this as its top-level `mime_type` and keys each part's
# `files` map by it, so per-fragment narrowing picks the right file. See
# docs/plans/parallelization/09-manual-edits-as-parts.md (decision 5). The edit dataset is
# assembled by the backend construction endpoint, not written here; this is its canonical
# declaration beside the family it belongs to.
XYZ_DIFF_MIME = "application/x-aarhusxyz-diff-msgpack"

# The layer tables that place layers in depth, in libaarhusxyz names. A
# resistivity model has them; AEM data has layer tables (gates, STDs, InUse
# flags) but none of these, so it cannot be exported in 3D.
LAYER_DEPTHS = {"dep_top", "dep_bot", "height"}


def _has_layer_depths(xyz):
    """Whether xyz is a resistivity model, with layer depths [m] to export in 3D."""
    return any(default_name_mapper(key) in LAYER_DEPTHS for key in xyz.layer_data)


class DatasetWriter:
    """Write a normalized XYZ model to storage in all supported formats.

    The XYZ object must be normalized before writing — split_by_line() relies
    on xyz.line_id_column, which is only available after normalization.
    """

    def __init__(self, xyz, gex, dataset_name, process_id, process_version,
                 storage_base, storage_kwargs, extra_files=None, dataset_id=None):
        """
        Args:
            xyz: libaarhusxyz.XYZ instance (normalized before calling).
            gex: libaarhusxyz.GEX instance.
            dataset_name: Name for this dataset.
            process_id: Process ID.
            process_version: Process version number (string or int).
            storage_base: Storage base URL.
            storage_kwargs: fsspec storage arguments.
            extra_files: Optional {mime_type: (filename, text)} written beside
                the dataset and listed in its info.json, e.g. a run report.
            dataset_id: Optional explicit dataset id. Defaults to a fresh uuid4
                (the whole-dataset case). Fan-out passes a deterministic id
                (fragment_dataset_id) so every fragment of one output writes into
                the same dataset dir.
        """
        self.xyz = xyz
        self.gex = gex
        self.dataset_name = dataset_name
        self.storage_kwargs = storage_kwargs
        self.extra_files = extra_files or {}
        self.dataset_id = dataset_id or str(uuid.uuid4())
        self.prefix = (
            f"{storage_base}/processes/{process_id}/{process_version}"
            f"/datasets/{self.dataset_id}")
        # Three-way msgpack media type, decided solely by the presence of a
        # resistivity layer keyed "rho" (the runner's libaarhusxyz ALC key):
        #   - has "rho"  → resistivity-model mime (…-model-msgpack)
        #   - no "rho"   → data mime (…-data-msgpack)
        # The importer NEVER produces the legacy generic "…-msgpack" any more —
        # that mime now denotes only pre-split "mixed" datasets, which plot layer
        # types still accept for backward compatibility. The media type is both
        # the top-level mime and the files-map key (they move together, as
        # Dataset.url requires).
        _layers = getattr(xyz, "layer_data", None) or {}
        self.msgpack_mime = (
            "application/x-aarhusxyz-model-msgpack"
            if "rho" in _layers
            else "application/x-aarhusxyz-data-msgpack")

    # ── orchestration ──────────────────────────────────────────────────────
    def write(self):
        """Write root, every flight-line part, and info.json. Returns the id."""
        files = self.write_root()
        parts = self.write_parts()
        self.write_info(files, parts)
        return self.dataset_id

    # ── single-file writers (each overridable) ──────────────────────────────
    def _open(self, url, mode="w"):
        return fsspec.open(url, mode, **self.storage_kwargs)

    def write_msgpack(self, xyz, url):
        print(f"Writing msgpack to: {url}")
        with self._open(url, "wb") as f:
            xyz.to_msgpack(f, gex=self.gex)

    def write_geojson(self, xyz, url):
        buffer = io.StringIO()
        xyz.to_geojson(buffer)
        geojson = json.loads(buffer.getvalue())
        for feature in geojson.get("features", []):
            feature.setdefault("properties", {})["dataset_id"] = self.dataset_id
        print(f"Writing geography to: {url}")
        with self._open(url) as f:
            json.dump(geojson, f)

    def write_xyz(self, xyz, url):
        print(f"Writing XYZ to: {url}")
        with self._open(url, "wb") as f:
            xyz.dump(f)

    def write_gex(self, url):
        print(f"Writing GEX to: {url}")
        with self._open(url, "wb") as f:
            self.gex.dump(f)

    def compute_stats(self, xyz):
        """The stats dict(s) for one scope, keyed by variant name.

        Returns {variant_name: stats_dict}; the None key is the standard
        ``stats.json``. Subclasses override only this to add variants (e.g. the
        model comparison's above-DOI masks) or extra fields — the file I/O and
        info.json registration in write_stats stay shared.
        """
        return {None: compute_xyz_stats(xyz)}

    def write_stats(self, xyz, stats_url_for):
        """Write the stats file(s) for one scope (root or a flight line) and
        return {mime_type: url} to merge into that scope's file map.

        `stats_url_for(variant_name)` returns the url for a stats file;
        variant_name None is the standard ``stats.json``. Variants are listed
        under STATS_MIME + ";mask={name}" so the overall stays backward-compatible.
        """
        files = {}
        for variant_name, stats in self.compute_stats(xyz).items():
            url = stats_url_for(variant_name)
            print(f"Writing stats to: {url}")
            with self._open(url) as f:
                json.dump(stats, f, indent=2)
            mime = (STATS_MIME if variant_name is None
                    else f"{STATS_MIME};mask={variant_name}")
            files[mime] = url
        return files

    def write_vtk_glb(self, xyz, vtk_url, glb_url, label=""):
        """Write VTK + GLB for a resistivity model (has layer depths); data has
        none, so it gets no 3D forms. 3D export is best-effort: a failure logs a
        warning and leaves the rest intact."""
        files = {}
        if not _has_layer_depths(xyz):
            return files
        try:
            print(f"Writing VTK to: {vtk_url}")
            with self._open(vtk_url) as f:
                xyz.to_vtk(f)
            files["model/vnd.vtk"] = vtk_url

            print(f"Writing GLB to: {glb_url}")
            glb_buffer = io.BytesIO()
            xyz.to_glb(glb_buffer)
            glb_buffer.seek(0)
            with self._open(glb_url, "wb") as f:
                f.write(glb_buffer.read())
            files["model/gltf-binary"] = glb_url
        except Exception as e:
            print(f"Warning: Could not write 3D formats (VTK/GLB){label}: {e}")
            print("Continuing without 3D model exports...")
        return files

    # ── root ─────────────────────────────────────────────────────────────────
    def write_root(self):
        p = self.prefix
        self.write_msgpack(self.xyz, f"{p}/root.msgpack")
        self.write_geojson(self.xyz, f"{p}/root.geojson")
        self.write_xyz(self.xyz, f"{p}/root.xyz")
        self.write_gex(f"{p}/root.gex")

        files = {
            self.msgpack_mime: f"{p}/root.msgpack",
            "application/geo+json": f"{p}/root.geojson",
            "text/x-aarhusxyz": f"{p}/root.xyz",
            "text/x-aarhusxyz-gex": f"{p}/root.gex",
        }
        files.update(self.write_stats(self.xyz, self._root_stats_url))

        for mime_type, (filename, text) in self.extra_files.items():
            url = f"{p}/{filename}"
            print(f"Writing {filename} to: {url}")
            with self._open(url) as f:
                f.write(text)
            files[mime_type] = url

        files.update(self.write_vtk_glb(self.xyz, f"{p}/root.vtk", f"{p}/root.glb"))
        return files

    def _root_stats_url(self, mask_name):
        return (f"{self.prefix}/stats.json" if mask_name is None
                else f"{self.prefix}/stats.{mask_name}.json")

    # ── flight-line parts ──────────────────────────────────────────────────
    def write_parts(self):
        parts = {}
        xyz = self.xyz
        # xyz.line_id_column handles all column-name variants; only split when
        # there is a line column and more than one sounding.
        if xyz.line_id_column and len(xyz.flightlines) > 1:
            print(f"Splitting {len(xyz.flightlines)} soundings into flight lines "
                  f"using column '{xyz.line_id_column}'...")
            for fline, line_xyz in xyz.split_by_line().items():
                fline_str = slugify.slugify(str(fline), separator="_")
                parts[fline_str] = {"files": self.write_part(fline_str, line_xyz)}
        return parts

    def write_part(self, fline_str, line_xyz):
        d = f"{self.prefix}/parts"
        self.write_msgpack(line_xyz, f"{d}/{fline_str}.msgpack")
        self.write_geojson(line_xyz, f"{d}/{fline_str}.geojson")
        self.write_xyz(line_xyz, f"{d}/{fline_str}.xyz")

        files = {
            self.msgpack_mime: f"{d}/{fline_str}.msgpack",
            "application/geo+json": f"{d}/{fline_str}.geojson",
            "text/x-aarhusxyz": f"{d}/{fline_str}.xyz",
        }

        def stats_url_for(mask_name):
            return (f"{d}/{fline_str}.stats.json" if mask_name is None
                    else f"{d}/{fline_str}.{mask_name}.stats.json")
        files.update(self.write_stats(line_xyz, stats_url_for))

        files.update(self.write_vtk_glb(
            line_xyz, f"{d}/{fline_str}.vtk", f"{d}/{fline_str}.glb",
            label=f" for part {fline_str}"))
        return files

    # ── index ────────────────────────────────────────────────────────────────
    def write_info(self, files, parts):
        info = {
            "id": self.dataset_id,
            "mime_type": self.msgpack_mime,
            "dataset_name": self.dataset_name,
            "files": files,
            "parts": parts,
        }
        url = f"{self.prefix}/info.json"
        print(f"Writing dataset info to: {url}")
        with self._open(url) as f:
            json.dump(info, f, indent=2)

    # ── per-part fragment write + marker (fan-out) ─────────────────────────────
    def write_part_fragment(self, fline_str, extra_files=None, gridding=None):
        """Write ONE part of this output and its atomic ``index.json`` marker.

        The fan-out counterpart of :meth:`write`. ``self.xyz`` is the single
        part's data (the pod ran the process on one input part); this writes that
        part's ``parts/<slug>.*`` files and, LAST and ATOMICALLY, the per-part
        ``parts/<slug>.index.json`` marker. It writes **no root** — the output is
        rootless; the backend merges the markers of all fragments into the
        dataset's canonical ``info.json`` (see
        docs/plans/parallelization/architecture/version-fragments.md "Output
        layout and assembly").

        The marker carries this dataset's metadata scalars (``id``, ``mime_type``,
        ``dataset_name`` — written by the process, identical across all fragments
        of one output) and exactly this part's ``files`` entry; the backend copies
        them verbatim and knows nothing process-specific. ``extra_files`` (e.g. a
        per-part run report) are written beside the part and folded into its files.

        ``gridding`` (plan 08): when the input part carried a ``gridding`` block
        (a grid cell — ``{"bbox": [x0,y0,x1,y1], "margin": d}``), a fragmentable
        process (fragmentable inversion) passes it through here so it rides into
        the part entry exactly as :meth:`write_gridded` records it. The generic
        backend marker-merge copies the whole part entry verbatim, so the output
        dataset's ``info.json`` parts carry ``gridding`` too — the self-describing
        signal blend-join reads to detect gridded input and to compute its
        separable-bilinear blend weights (join.md). Absent (line-partitioned
        input) → no ``gridding`` key → downstream join concatenates (plan 06).

        Returns the part's primary (msgpack) data-file URL.
        """
        files = self.write_part(fline_str, self.xyz)

        d = f"{self.prefix}/parts"
        for mime_type, (filename, text) in (extra_files or {}).items():
            url = f"{d}/{fline_str}.{filename}"
            print(f"Writing {filename} to: {url}")
            with self._open(url) as f:
                f.write(text)
            files[mime_type] = url

        part_entry = {"files": files}
        if gridding is not None:
            part_entry["gridding"] = gridding
        marker = {
            "id": self.dataset_id,
            "mime_type": self.msgpack_mime,
            "dataset_name": self.dataset_name,
            "parts": {fline_str: part_entry},
        }
        # The commit marker for this part: written LAST (after every part file is
        # durably written) and ATOMICALLY (temp-then-rename), so a crash can only
        # ever drop it, never leave a half-written one the backend would merge.
        self._write_json_atomic(f"{d}/{fline_str}.index.json", marker)
        return files.get(self.msgpack_mime)

    # ── gridded (overlapping, rootless) write ──────────────────────────────────
    def write_gridded(self, cells):
        """Write a ROOTLESS gridded dataset: one part per cell + a complete
        ``info.json``, no root.

        ``cells`` is an iterable of ``(slug, cell_xyz, gridding)`` — ``slug`` the
        cell's part name (e.g. ``cell_3_-1``), ``cell_xyz`` that cell's soundings,
        ``gridding`` a ``{"bbox": [x0, y0, x1, y1], "margin": d}`` block. Each cell is
        written in the usual per-part formats (:meth:`write_part`) and its part entry
        is extended from ``{files: {...}}`` to ``{files: {...}, gridding: {...}}`` — a
        pure split↔join contract that the generic manifest carries through as a plain
        leaf (grid-split.md decision 1).

        The resulting ``info.json`` has an EMPTY top-level ``files`` map (rootless —
        the overlapping cells have no valid naive whole-survey merge; the blend-join
        of plan 08 produces a whole) and a ``parts`` map of every cell. Grid-split is
        a whole-survey (non-fan-out) process, so it writes this canonical manifest
        itself; the backend records it by the ordinary whole-run output scan
        (``_create_outputs``) with no per-part fragment markers involved.

        Returns the dataset id.
        """
        parts = {}
        for slug, cell_xyz, gridding in cells:
            files = self.write_part(slug, cell_xyz)
            parts[slug] = {"files": files, "gridding": gridding}
        if not parts:
            raise ValueError("write_gridded got no cells to write")
        self.write_info({}, parts)  # files={} → rootless, parts-only
        return self.dataset_id

    def _write_json_atomic(self, url, obj):
        """Write JSON to ``url`` as a SINGLE direct write (no temp+rename).

        On an object store a single ``PutObject`` is already atomic — the object is
        invisible until fully written, so a crash leaves the marker absent (→ the
        backend derives the fragment FAILED), never partial. A temp-then-``fs.mv`` is
        both unnecessary AND forbidden here: ``mv`` is copy(HeadObject+CopyObject)
        +delete, but the pod's storage credential is write-scoped (PutObject only —
        it reads inputs through the backend HTTP proxy, not S3), so copy/head 403s.
        Markers are tiny → single-part upload → atomic. See
        docs/plans/parallelization/architecture/fragment-store.md
        ("Why not move-at-commit").
        """
        with self._open(url) as f:
            json.dump(obj, f, indent=2)


def write_dataset(xyz, gex, dataset_name, process_id, process_version,
                  storage_base, storage_kwargs, extra_files=None, part=None,
                  gridding=None):
    """Write a dataset to storage with all supported formats and flight line
    parts. Thin wrapper over DatasetWriter; returns the dataset id (UUID str).

    The xyz object must be normalized before calling this function.

    When ``part`` is given (a part slug, the fan-out case), ``xyz`` is that one
    part's data and this writes only ``parts/<slug>.*`` + its atomic marker, with
    **no root** — using the deterministic :func:`fragment_dataset_id` so every
    fragment of this output (same ``dataset_name``) shares one dataset dir. When
    ``part`` is None (the whole-dataset case) this is unchanged: root + every part
    + a complete ``info.json``, under a fresh random id.

    ``gridding`` (plan 08, fan-out only): the input cell part's ``gridding`` block
    to carry through into this output part's marker, so blend-join can read it from
    the output manifest (see :meth:`DatasetWriter.write_part_fragment`). None for a
    line-partitioned (non-gridded) input.
    """
    if part is not None:
        writer = DatasetWriter(
            xyz, gex, dataset_name, process_id, process_version,
            storage_base, storage_kwargs,
            dataset_id=fragment_dataset_id(process_id, process_version, dataset_name))
        writer.write_part_fragment(part, extra_files=extra_files, gridding=gridding)
        return writer.dataset_id
    return DatasetWriter(
        xyz, gex, dataset_name, process_id, process_version,
        storage_base, storage_kwargs, extra_files).write()
