"""The offline bundle: build it on the development machine, verify it on the target.

* contents: what is included / excluded
* build:    copy + SHA-256 manifest (``python main.py bundle build --out <folder>``)
* verify:   check a copy against the manifest (``python main.py bundle verify``)
"""

from evalkit.bundle.build import build_bundle
from evalkit.bundle.verify import verify_bundle

__all__ = ["build_bundle", "verify_bundle"]
