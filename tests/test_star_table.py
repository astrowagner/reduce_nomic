"""Tests of analysis/klip_tpe_queue_2026-12/star_table.py's angle and coverage helpers."""
import importlib.util
import os

import numpy as np
import pytest

HERE = os.path.dirname(os.path.abspath(__file__))
SPEC = importlib.util.spec_from_file_location(
    "star_table", os.path.join(HERE, "..", "analysis", "klip_tpe_queue_2026-12", "star_table.py"))
st = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(st)


def test_unwrapped_span_across_180():
    """Angles running 170, 179, -178, -170 span 20 deg, not 349."""
    assert st.unwrapped_span([170.0, 179.0, -178.0, -170.0]) == pytest.approx(20.0)
    assert st.unwrapped_span([-30.0, 0.0, 40.0, np.nan]) == pytest.approx(70.0)
    assert np.isnan(st.unwrapped_span([np.nan]))


def test_parse_coverage(tmp_path):
    """The share of each circle is read from position_coverage.py's lines."""
    p = tmp_path / "c.txt"
    p.write_text('header\n2.00" (111.7 px):  83% of the circle reaches 0.4, 100% has any data; median 0.83\n'
                 '4.00" (223.5 px):   0% of the circle reaches 0.4,  86% has any data; median 0.12\n')
    assert st.parse_coverage(str(p)) == {2.0: 83.0, 4.0: 0.0}
