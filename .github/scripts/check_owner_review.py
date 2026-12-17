"""Checks that every changed file in a pull request is approved by one of its owners.

Owners come from .github/CODEOWNERS (the last matching line wins, as on GitHub). The pull
request's author cannot approve their own change.

The free GitHub plan cannot make this a merge requirement on a private repo, so the check
runs on every pull request (a red cross until an owner approves) and, after a merge to
main, opens an issue if a pull request went in without owner approval.

Usage:
  check_owner_review.py pr <number>       # exit 1 if owner approval is missing
  check_owner_review.py merged <sha>      # open an issue for a merged PR that lacked it

Needs GH_TOKEN and REPO (owner/name) in the environment. Standard library only.
"""
import fnmatch
import json
import os
import sys
import urllib.error
import urllib.request

API = "https://api.github.com"
REPO = os.environ["REPO"]
TOKEN = os.environ["GH_TOKEN"]
# Founders may merge without a second review while the team is two people.
# Remove this once employees join.
FOUNDERS = {"ankita-auth", "jibitesh-auth"}


def api(path, method="GET", body=None):
    req = urllib.request.Request(
        API + path,
        method=method,
        data=json.dumps(body).encode() if body is not None else None,
        headers={
            "Authorization": f"Bearer {TOKEN}",
            "Accept": "application/vnd.github+json",
            "X-GitHub-Api-Version": "2022-11-28",
        },
    )
    with urllib.request.urlopen(req) as resp:
        return json.load(resp)


def paged(path):
    items, page = [], 1
    while True:
        sep = "&" if "?" in path else "?"
        batch = api(f"{path}{sep}per_page=100&page={page}")
        items += batch
        if len(batch) < 100:
            return items
        page += 1


def read_codeowners():
    rules = []
    with open(".github/CODEOWNERS", encoding="utf-8") as f:
        for line in f:
            line = line.split("#", 1)[0].strip()
            if line:
                pattern, *owners = line.split()
                rules.append((pattern, [o.lstrip("@") for o in owners]))
    return rules


def matches(pattern, path):
    """CODEOWNERS patterns (gitignore-style): /x anchored at the root, x/ a folder, * any."""
    anchored = pattern.startswith("/")
    p = pattern.strip("/")
    if pattern == "*":
        return True
    if pattern.endswith("/"):
        return path.startswith(p + "/") if anchored else f"/{p}/" in f"/{path}"
    if anchored or "/" in p:
        return fnmatch.fnmatch(path, p) or path.startswith(p + "/")
    return any(fnmatch.fnmatch(part, p) for part in path.split("/"))


def owners_for(path, rules):
    found = []
    for pattern, owners in rules:
        if matches(pattern, path):
            found = owners
    return found


def team_members(slug_with_org):
    org, slug = slug_with_org.split("/", 1)
    try:
        return {m["login"] for m in paged(f"/orgs/{org}/teams/{slug}/members")}
    except urllib.error.HTTPError:
        return None  # the workflow token cannot read teams: accept any reviewer


def missing_approvals(number):
    pr = api(f"/repos/{REPO}/pulls/{number}")
    author = pr["user"]["login"]
    latest = {}
    for review in paged(f"/repos/{REPO}/pulls/{number}/reviews"):
        if review["state"] in ("APPROVED", "CHANGES_REQUESTED", "DISMISSED"):
            latest[review["user"]["login"]] = review["state"]
    approvers = {u for u, s in latest.items() if s == "APPROVED" and u != author}

    rules = read_codeowners()
    missing = {}
    for f in paged(f"/repos/{REPO}/pulls/{number}/files"):
        owners = owners_for(f["filename"], rules)
        if not owners:
            continue
        ok = False
        for owner in owners:
            if "/" in owner:
                members = team_members(owner)
                ok = bool(approvers) if members is None else bool(approvers & members)
            else:
                ok = owner in approvers
            if ok:
                break
        if not ok:
            missing.setdefault(" ".join("@" + o for o in owners), []).append(f["filename"])
    return pr, author, missing


def report(missing):
    lines = []
    for owners, files in missing.items():
        shown = ", ".join(f"`{f}`" for f in files[:5])
        more = f" and {len(files) - 5} more" if len(files) > 5 else ""
        lines.append(f"- {shown}{more}: needs approval from {owners}")
    return "\n".join(lines)


def main():
    mode, arg = sys.argv[1], sys.argv[2]
    if mode == "pr":
        _, author, missing = missing_approvals(arg)
        if missing:
            print(f"Waiting for owner approval (author: {author}):\n{report(missing)}")
            owners = " or ".join(missing)
            print(f"::error title=Owner review::Waiting for approval from {owners}")
            sys.exit(1)
        print("Every changed file is approved by one of its owners.")
    elif mode == "merged":
        prs = [p for p in api(f"/repos/{REPO}/commits/{arg}/pulls") if p.get("merged_at")]
        for p in prs:
            pr, author, missing = missing_approvals(p["number"])
            if missing and author not in FOUNDERS:
                api(f"/repos/{REPO}/issues", "POST", {
                    "title": f"Merged without owner review: #{pr['number']}",
                    "body": f"#{pr['number']} by {author} was merged by "
                            f"{pr['merged_by']['login']} without approval from:\n{report(missing)}",
                    "labels": ["priority: P1"],
                })
                print(f"Opened an issue for #{pr['number']}.")
                sys.exit(1)
        print("Merged pull requests had owner approval (or came from a founder).")


if __name__ == "__main__":
    main()
