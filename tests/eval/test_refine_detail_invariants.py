import json
from pathlib import Path

import pytest

from tribe_service.tests.test_llm_layer import assert_refine_detail_invariants


_DETAIL_CASE_NAMES = {
    "en-b2b-offer": {"Fenvor Relay"},
    "en-linkedin-first-message": {"Veylor"},
    "en-landing-hero": {"Wovelt Shelf"},
    "tr-ad-copy": {"Kadrom Tel Yuvası"},
    "tr-tour-agency": {"Varel Koyu"},
}


@pytest.mark.parametrize(("source", "names"), [
    pytest.param(case["message"], _DETAIL_CASE_NAMES.get(case["id"], set()), id=case["id"])
    for case in json.loads(Path(__file__).with_name("cases.json").read_text(encoding="utf-8"))
])
def test_refine_detail_invariants(source, names):
    assert_refine_detail_invariants(source, names)
