"""Write the data of the public demo page: one finished review of a public contract.

`MERIDIAN_CLAUSE_MODEL=<folder> python scripts/export_demo.py` downloads the contract, reads it with
the clause model as the server reads an upload, enters the names of the parties, and writes the
review as JSON. The page is built from that file, so building it needs no model.
"""

import argparse
import json
import logging
import tempfile
import time
from datetime import UTC, datetime
from pathlib import Path

from pydantic import BaseModel, ConfigDict

from meridian.common.config import VersionedConfig, config_dir, get_contracts_config, load_config
from meridian.common.results import git_sha
from meridian.common.settings import get_settings
from meridian.contracts.clause_model import load_clause_model, read_release
from meridian.contracts.parties import Parties
from meridian.contracts.playbook import Playbook
from meridian.contracts.review import Progress, Review
from meridian.contracts.service import ContractService
from meridian.contracts.store import ContractStore
from meridian.eval.qasper import DownloadConfig, fetch_archive

logger = logging.getLogger(__name__)

# ============= Constants =============

DEFAULT_CONFIG_PATH = "configs/contracts_demo.yaml"
# the page shows no Word file, so nobody's name is on a change
AUTHOR = "Reviewer"
POLL_S = 1.0


# ============= Config =============


class DemoContract(BaseModel):
    """The published contract, its name on the page, and what it calls the parties."""

    model_config = ConfigDict(extra="forbid")

    file: DownloadConfig
    data_dir: str
    name: str
    we: str
    they: str


class DemoSource(BaseModel):
    """What the page says about where the contract comes from."""

    model_config = ConfigDict(extra="forbid")

    parties: str
    filing: str
    dataset: str
    dataset_url: str
    publisher: str
    license: str
    license_url: str


class DemoConfig(VersionedConfig):
    """configs/contracts_demo.yaml."""

    contract: DemoContract
    source: DemoSource
    output: str


# ============= Review =============


def finished_review(contract: DemoContract, data: bytes) -> tuple[Review, str]:
    """Return the review of a contract after the model has read it, and the name of the model."""
    config = get_contracts_config().model_copy(update={"change_author": AUTHOR})
    playbook = load_config(Playbook, config_dir() / config.playbook)
    folder = Path(get_settings().clause_model_dir).expanduser()
    release = read_release(folder)
    with tempfile.TemporaryDirectory() as store_folder:
        service = ContractService(
            config,
            playbook,
            ContractStore(store_folder),
            lambda: load_clause_model(folder, config.model_threads),
            list(release.questions),
        )
        service.reader.start()
        try:
            contract_id = service.upload(contract.name, data).id
            while service.review(contract_id).progress in {Progress.WAITING, Progress.READING}:
                time.sleep(POLL_S)
            review = service.set_parties(contract_id, Parties(contract.we, contract.they))
        finally:
            service.reader.stop()
    if review.progress != Progress.DONE:
        raise RuntimeError(f"the contract is {review.progress}: {review.problem}")
    return review, release.name


def main() -> None:
    """Write the data of the demo page."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default=DEFAULT_CONFIG_PATH)
    parser.add_argument("--output", help="another file than the one in the config")
    args = parser.parse_args()
    config = load_config(DemoConfig, Path(args.config))
    path = fetch_archive(config.contract.file, config.contract.data_dir)
    review, model_name = finished_review(config.contract, path.read_bytes())
    demo = {
        "source": config.source.model_dump(),
        "made": {
            "date": datetime.now(UTC).strftime("%Y-%m-%d"),
            "commit": git_sha(),
            "model": model_name,
        },
        # an id of its own would change with every run
        "review": review.model_copy(update={"id": "demo"}).model_dump(mode="json"),
    }
    output = Path(args.output or config.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(demo, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    print(output)


if __name__ == "__main__":
    main()
