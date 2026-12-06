"""Join a rootless dataset into a rooted, line-partitioned one.

A fragmentable process (plan 03) emits a **rootless** dataset: one part per
flightline, no ``root.*`` files, so its derived ``url`` is null and it can be
neither exported nor fed to a non-fragmented whole-survey consumer. ``join`` is
the one process that writes a real whole-survey ``root.*``, closing that gap.

This is the **concatenation** path (plan 06): the input parts are non-overlapping
line parts, so the whole survey is a trivial concatenation of them — no blending
(blending overlapping gridded cells is plan 08). ``join`` reads every part of the
input, merges them into one ``libaarhusxyz.XYZ`` with the library's multi-XYZ
merge constructor (the Python analogue of the frontend ``_mergeXYZObjects``), and
writes **only** the new ``root.*`` files. Its ``info.json`` lists the new root in
``files`` and **copies the input manifest's ``parts`` map verbatim** — the line
parts are unchanged, so they are referenced, not re-serialised. This keeps
part-URL stability for anything that consumes join's output per line.

``join`` is a **whole-survey process** — it reads all parts — so it is **not
fragmentable** (``x-fragmentable: "whole"``): the coordinator runs it as one
single-fragment whole-dataset job (``part_path`` is ``None``), the existing
non-fan-out path. A dataset input is referenced by its ``info.json`` manifest URL
(rootless-datasets.md "The url field"), which for a whole run arrives in
``input_data`` unchanged (no narrowing).
"""

import json

import fsspec
import libaarhusxyz.export.msgpack
from libaarhusxyz import XYZ

from .dataset_utils import DatasetWriter
from .utils import localize_urls


class Join:
    """Concatenate a rootless (line-partitioned) dataset into a rooted one."""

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
                "export or to feed a non-fragmented whole-survey process. The "
                "non-overlapping line parts are concatenated unchanged; only the "
                "whole-survey root is newly written."),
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
