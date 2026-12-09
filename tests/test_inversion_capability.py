"""Inversion fan-out capability — docs/plans/parallelization-fanout-mode.md.

Fan-out mode is platform metadata, not a schema parameter. Inversion declares the
**optional** capability with a **whole-survey default** (`x-fragmentable-default: "whole"`),
so an existing inversion stays one whole job unless the user opts into per-part fan-out via
the generic fan-out control. The whole-vs-per-part choice is NOT a schema property — there is
no `per_part` (or any fan-out) key in `properties`; the backend reads the top-level
`ProcessVersion.fragmentable` field instead (its decision is tested in
`backend/test_inversion_fanout.py`).
"""

from aem_processes.inversion_process import Inversion


def test_inversion_declares_optional():
    """The capability is `optional` — both as the class attribute and in the schema the
    backend coordinator reads."""
    assert Inversion.fragmentable == "optional"
    assert Inversion.schema()["x-fragmentable"] == "optional"


def test_inversion_defaults_to_whole():
    """`optional` defaults to whole-survey (x-fragmentable-default: "whole") — so an existing
    inversion stays a single job when the caller omits the choice."""
    assert Inversion.schema()["x-fragmentable-default"] == "whole"


def test_no_fan_out_property_in_schema():
    """Fan-out mode is platform metadata, not a parameter: there is NO per_part (or other
    fan-out) property, and only input_data + system are required, exactly as before."""
    schema = Inversion.schema()
    assert "per_part" not in schema["properties"]
    assert "fragmentable" not in schema["properties"]
    assert set(schema["required"]) == {"input_data", "system"}
