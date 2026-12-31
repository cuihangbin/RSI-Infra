"""Interactive owner-side launcher. Never run this from a PR checkout or CI."""

import argparse
import json
import os
import re
import subprocess
import sys

REPO = "cuihangbin/RSI-Infra"
REMOTE = 'exec "$HOME/.rsi-gpu/venv/bin/python" -I -m rsi_infra.approved'


def api(path):
    out = subprocess.check_output(["gh", "api", "--hostname", "github.com", path])
    return json.loads(out)


def verify(job):
    if api("user")["login"].lower() != REPO.split("/")[0]:
        raise SystemExit("Only the repository owner may approve GPU use.")
    root = "repos/" + REPO
    comment = api(f"{root}/issues/comments/{job['comment']}")
    pr = api(f"{root}/pulls/{job['pr']}")
    if (pr["state"] != "open" or not pr["head"]["repo"]
            or pr["base"]["sha"] != job["base"] or pr["head"]["sha"] != job["head"]
            or comment["issue_url"] != pr["issue_url"]
            or comment["body"].strip() != f"/{job['action']} run"
            or comment["user"]["type"] != "User"
            or comment["created_at"] != comment["updated_at"]):
        raise SystemExit("Stale or invalid request. Request again on the open PR.")
    if comment["user"]["id"] != pr["user"]["id"]:
        role = api(f"{root}/collaborators/{comment['user']['login']}/permission")
        if role["permission"] not in ("admin", "write"):
            raise SystemExit("Requester lacks permission.")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("pr", type=int)
    parser.add_argument("comment", type=int)
    parser.add_argument("base")
    parser.add_argument("head")
    parser.add_argument("action", choices=["benchmark", "profile", "rsi"])
    args = parser.parse_args(argv)
    host = os.environ.get("RSI_GPU_HOST", "")
    if (min(args.pr, args.comment) <= 0 or not re.fullmatch(r"[a-zA-Z0-9][\w.-]*", host)
            or not all(re.fullmatch("[0-9a-f]{40}", s) for s in (args.base, args.head))):
        parser.error("Set RSI_GPU_HOST to a private SSH alias and use the exact request IDs.")
    if not sys.stdin.isatty():
        raise SystemExit("Approval requires an interactive terminal.")
    job = vars(args)
    verify(job)
    print(f"{REPO} PR #{args.pr}, comment {args.comment}, host {host}")
    print(f"Base {args.base}\nHead {args.head}")
    phrase = f"approve {args.action} {args.comment} {args.head[:12]}"
    if input(f"Type '{phrase}' to authorize one GPU job: ") != phrase:
        raise SystemExit("Not approved. No SSH connection made.")
    verify(job)
    subprocess.run(
        ["ssh", "-T", "-oBatchMode=yes", "-oForwardAgent=no", "-oClearAllForwardings=yes",
         "-oStrictHostKeyChecking=yes", host, REMOTE],
        input=json.dumps(job), text=True, check=True,
    )


if __name__ == "__main__":
    main()
