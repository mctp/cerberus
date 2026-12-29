"""Fail the CPU job if pytest skipped a test in either suite."""

import sys
from xml.etree import ElementTree

for report in sys.argv[1:]:
    skipped = ElementTree.parse(report).find(".//skipped")
    if skipped is not None:
        sys.exit(f"Unexpected skip in {report}: {skipped.get('message')}")
