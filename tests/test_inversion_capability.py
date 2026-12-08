"""Inversion fan-out capability — docs/plans/parallelization-cleanup.md §2.1.

Plan-08 shipped inversion as **parts-only** (``x-fragmentable == "per_part"``), which
silently turned every existing whole-survey inversion into a per-flightline fan-out.
The cleanup gives inversion the **either** capability with **whole-survey as the
default**, exposed through a per-run ``per_part`` boolean parameter: an existing
inversion stays one whole job unless the user opts into per-flightline fan-out, while a
gridded input (grid-split cells) still fans out per cell regardless (that last rule is
the coordinator's, tested in ``backend/test_inversion_fanout.py``).
"""

from aem_processes.inversion_process import Inversion


def test_inversion_declares_either():
    """The capability is `either` (not parts-only) — both as the class attribute and in
    the schema the backend coordinator reads."""
    assert Inversion.fragmentable == "either"
    assert Inversion.schema()["x-fragmentable"] == "either"


def test_per_part_mode_param_defaults_to_whole():
    """`either` exposes the whole-vs-per-part choice as a `per_part` boolean param whose
    default is False (whole survey) — so an existing inversion stays a single job."""
    per_part = Inversion.schema()["properties"]["per_part"]
    assert per_part["type"] == "boolean"
    assert per_part["default"] is False


def test_mode_param_is_optional_not_required():
    """The mode param is optional (defaulting to whole); only input_data + system are
    required, exactly as before."""
    schema = Inversion.schema()
    assert "per_part" not in schema["required"]
    assert set(schema["required"]) == {"input_data", "system"}
