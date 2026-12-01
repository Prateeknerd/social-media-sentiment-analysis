"""Require only the documented missing-artifact skips in a clean CI checkout."""
import sys
import xml.etree.ElementTree as ET
from pathlib import Path

EXPECTED_SKIPS = {
    ("test_api_integration", "test_both_frozen_models_predict_on_cpu_without_fitting"),
    ("test_model", "test_real_selected_model_loads_if_available"),
    ("test_transformer", "test_trained_checkpoint_if_available"),
    ("test_database_postgres", "test_small_real_ingestion_is_idempotent"),
}


def main(path: str) -> None:
    root = ET.parse(Path(path)).getroot()
    tests = root.findall(".//testcase")
    skipped = {
        (case.attrib["classname"].split(".")[-1], case.attrib["name"])
        for case in tests if case.find("skipped") is not None
    }
    db_passed = sum(
        case.attrib["classname"].split(".")[-1] == "test_database_postgres"
        and not any(case.find(kind) is not None for kind in ("skipped", "failure", "error"))
        for case in tests
    )
    failed = sum(any(case.find(kind) is not None for kind in ("failure", "error")) for case in tests)
    print(f"CI report: {len(tests)} tests, {len(skipped)} skipped, {failed} failed, {db_passed} database tests passed")
    if failed or skipped != EXPECTED_SKIPS or db_passed == 0:
        raise SystemExit(f"Unexpected CI outcome. Expected skips: {EXPECTED_SKIPS}; actual: {skipped}")


if __name__ == "__main__":
    main(sys.argv[1])
