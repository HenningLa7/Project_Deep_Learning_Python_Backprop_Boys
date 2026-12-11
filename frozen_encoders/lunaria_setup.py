"""Lunaria API key: store it outside the repository, and test that it works.

Lunaria (Magnolia Psychometrics) runs only on Magnolia's server. Every request needs a personal API key.
The key must never end up in git, so it is never written into the repository folder:

- It is kept in a file in your home folder, outside every project: ~/.config/magnolia/api_key
  (only your user account can read it).
- Or, if you prefer, in the environment variable MAGNOLIA_API_KEY (as in Magnolia's own examples). The variable
  wins if both exist.
- Never paste the key into code, a notebook, a chat with an AI assistant, or a file inside the repository.
- --set-key also installs a local git hook (.git/hooks/pre-commit) that blocks any commit whose changes contain
  the key. Git does not share hooks, so everyone who stores a key runs --set-key on their own clone.

Run in your own terminal (not through an AI assistant, so the key never shows up in a chat log):
    python frozen_encoders/lunaria_setup.py --set-key   # asks for the key (input hidden), stores it, installs
                                                        # the commit guard, tests the connection
    python frozen_encoders/lunaria_setup.py             # test only: model, revision and request limits

The test sends no project data: only two example items from Magnolia's documentation.

API calls are limited (about 4,000 per key in the pilot, as far as we know). Every client made here counts its
HTTP calls (retries included), stops before a run goes over its budget, and the scripts add each run's count to
a call log next to the key (~/.config/magnolia/calls_log.csv). The test costs 2 calls.
Other scripts get a ready client with:  from lunaria_setup import make_client
"""
import argparse
import datetime
import getpass
import json
import os
from pathlib import Path

import requests

try:
    from magnolia_api import Client
except ModuleNotFoundError:
    # Magnolia's client is not in the repository (it is theirs, not ours to publish): each team member saves it once.
    raise SystemExit("frozen_encoders/magnolia_api.py is missing. Copy the Python client from Magnolia's API "
                     "documentation (its /docs page, section \"Python and R\") into that file.")

API_URL = "https://api.magnolia-psychometrics.com/lunaria/v0"
KEY_VARIABLE = "MAGNOLIA_API_KEY"
KEY_FILE = Path.home() / ".config" / "magnolia" / "api_key"   # outside the repository on purpose
REPO_DIR = Path(__file__).resolve().parent.parent

# The call quota of the key, as we understand the pilot (check with Magnolia), and where the calls are logged.
CALL_QUOTA = 4000
CALL_LOG = KEY_FILE.parent / "calls_log.csv"   # next to the key, outside the repository: date, what ran, calls

# Local git hook: refuses a commit whose staged changes contain the key. Plain shell, so it runs without Python.
HOOK_FILE = REPO_DIR / ".git" / "hooks" / "pre-commit"
HOOK_MARKER = "Magnolia API key"
HOOK_SCRIPT = r"""#!/bin/sh
# Local hook (not part of the repository): blocks a commit if the staged changes contain the Magnolia API key.
# Installed by frozen_encoders/lunaria_setup.py --set-key. The key is never printed.
key="${MAGNOLIA_API_KEY:-}"
key_file="$HOME/.config/magnolia/api_key"
if [ -z "$key" ] && [ -f "$key_file" ]; then
    key=$(tr -d '[:space:]' < "$key_file")
fi
[ -z "$key" ] && exit 0
if git diff --cached --no-color --text | grep -qF -- "$key"; then
    echo "pre-commit: the staged changes contain the Magnolia API key. Commit blocked." >&2
    echo "Find it with: git diff --cached --name-only, remove it, then git add again." >&2
    exit 1
fi
exit 0
"""

# Two public example items from Magnolia's documentation (not project data).
EXAMPLE_ITEMS = {
    "E1": "I am the life of the party.",
    "E2": "I don't talk a lot.",
}


def load_api_key():
    """Return the API key from the environment variable or the key file. Never print it."""
    key = os.environ.get(KEY_VARIABLE, "").strip()
    if key != "":
        return key
    if KEY_FILE.exists():
        key = KEY_FILE.read_text(encoding="utf-8").strip()
        if key != "":
            return key
    raise SystemExit(f"No Lunaria API key found. Store it once with:\n"
                     f"    python frozen_encoders/lunaria_setup.py --set-key")


class CallBudgetExceeded(Exception):
    """Raised instead of making an API call that would go over the run's call budget."""


class CountingSession(requests.Session):
    """A requests session that counts every HTTP call (retries included) and refuses to exceed `budget`."""

    def __init__(self, budget):
        super().__init__()
        self.budget = budget
        self.calls = 0

    def request(self, *args, **kwargs):
        if self.calls >= self.budget:
            raise CallBudgetExceeded(f"this run's call budget ({self.budget} calls) is used up")
        self.calls += 1
        return super().request(*args, **kwargs)


def make_client(budget=10):
    """A Lunaria client with the stored key that makes at most `budget` API calls.

    The client never prints the key, not even in repr(). Its calls so far: client.session.calls.
    """
    return Client(API_URL, load_api_key(), session=CountingSession(budget))


def calls_logged():
    """Total API calls in the call log (only calls made by these scripts, plus any lines added by hand)."""
    if not CALL_LOG.exists():
        return 0
    total = 0
    for line in CALL_LOG.read_text(encoding="utf-8").splitlines()[1:]:   # skip the header
        total += int(line.rsplit(",", 1)[1])
    return total


def log_calls(client, what):
    """Add this run's number of API calls to the call log and print the running total."""
    calls = client.session.calls
    if calls > 0:
        CALL_LOG.parent.mkdir(parents=True, exist_ok=True)
        if not CALL_LOG.exists():
            CALL_LOG.write_text("date,what,calls\n", encoding="utf-8")
        with CALL_LOG.open("a", encoding="utf-8") as log:
            log.write(f"{datetime.date.today()},{what},{calls}\n")
    total = calls_logged()
    print(f"API calls: {calls} in this run; {total} logged so far, about {CALL_QUOTA - total} of {CALL_QUOTA} left.")


def set_key():
    """Ask for the key with hidden input and save it to KEY_FILE, readable only by you."""
    # Safety check: the key file must never be inside the repository (where git could pick it up).
    if REPO_DIR in KEY_FILE.resolve().parents:
        raise SystemExit(f"Refusing to store the key inside the repository: {KEY_FILE}")

    key = getpass.getpass("Paste your Magnolia API key (the input is not shown), then press Enter: ").strip()
    if key == "":
        raise SystemExit("No key entered: nothing saved.")

    KEY_FILE.parent.mkdir(parents=True, exist_ok=True)
    KEY_FILE.parent.chmod(0o700)          # folder: only you can open it
    KEY_FILE.write_text(key + "\n", encoding="utf-8")
    KEY_FILE.chmod(0o600)                 # file: only you can read and write it
    print(f"Key saved to {KEY_FILE} (outside the repository, only readable by you).")


def install_hook():
    """Install the commit guard (HOOK_SCRIPT) in this clone, unless another pre-commit hook is already there."""
    if not HOOK_FILE.parent.is_dir():
        print("No .git/hooks folder here (not a normal clone?): commit guard not installed.")
        return
    if HOOK_FILE.exists():
        if HOOK_MARKER in HOOK_FILE.read_text(encoding="utf-8"):
            print("Commit guard already installed.")
        else:
            print(f"{HOOK_FILE} already holds another hook: commit guard not installed. Add the lines of "
                  f"HOOK_SCRIPT in this file to it by hand.")
        return
    HOOK_FILE.write_text(HOOK_SCRIPT, encoding="utf-8")
    HOOK_FILE.chmod(0o755)  # git only runs hooks that are executable
    print("Commit guard installed: git now refuses commits that contain the key.")


def test_connection():
    """Ask the server which model it runs, then compute one example correlation."""
    client = make_client(budget=2)
    try:
        info = client.get("/model")
        print("Connected. /model says:")
        print(json.dumps(info, indent=2, ensure_ascii=False))

        correlations = client.item_correlations(EXAMPLE_ITEMS)
        print("\nExample from Magnolia's documentation (no project data):")
        print(correlations.round(2))
        print(f"model: {correlations.attrs.get('model')}, revision: {correlations.attrs.get('revision')}")
    finally:
        log_calls(client, "connection test")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--set-key", action="store_true", help="store your API key outside the repository")
    args = parser.parse_args()

    if args.set_key:
        set_key()
        install_hook()
    test_connection()


if __name__ == "__main__":
    main()
