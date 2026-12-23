"""Check the notebook and native test runtime from the mounted checkout."""

from hashlib import file_digest
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory

from NCrystal.plugins import browsePlugins

from processing.backends import njoy_processor
from application.ace_workflow import _runtime_provenance


def main():
    """Check checkout imports, the Liquids plugin, and native NJOY LEAPR."""
    checkout = Path.cwd().resolve()
    source = checkout / "processing/backends/njoy_processor.py"
    if Path(njoy_processor.__file__).resolve() != source:
        raise RuntimeError("The NJOY processor was imported outside the checkout.")
    if "Liquids" not in {name for name, _, _ in browsePlugins()}:
        raise RuntimeError("NCrystal did not load the Liquids plugin.")

    deck = Path("tests/fixtures/input_2.leapr").read_text(encoding="ascii")
    with TemporaryDirectory() as directory:
        output = Path(directory) / "graphite.endf"
        processor = njoy_processor.NjoyProcessor(njoy_exec=os.environ["TARA_NJOY_EXEC"], temp_dir=directory)
        with Path(processor.njoy_exec).open("rb") as stream:
            executable_sha256 = file_digest(stream, "sha256").hexdigest()
        print(json.dumps({**_runtime_provenance(), "njoy_sha256": executable_sha256},
                         sort_keys=True))
        processor.execute_leapr(deck, str(output))
        if not output.is_file() or output.stat().st_size == 0:
            raise RuntimeError("NJOY LEAPR produced no thermal scattering table")


if __name__ == "__main__":
    main()
