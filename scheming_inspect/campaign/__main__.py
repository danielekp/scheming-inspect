"""Run with python -m scheming_inspect.campaign."""

from .cli import main
from .manifest import CampaignError

if __name__ == "__main__":
    try:
        main()
    except CampaignError as exc:
        raise SystemExit(str(exc)) from exc
