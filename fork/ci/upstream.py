#!/usr/bin/env python3
"""Keep the fork up to date with Pollen (pollen-robotics/reachy_mini).

Two jobs, both used by the workflows in .github/workflows/ and runnable by hand
in a clone that has an ``upstream`` remote:

``merge-main``
    Merge Pollen's ``main`` into the current branch. Exit 0 when merged (or
    already up to date), 3 on conflicts: the merge is undone and the files and
    Pollen commits involved are listed, so a person (or Claude) knows where to
    look.

``release TAG``
    Build the fork's version of a Pollen release on the current branch:
    Pollen's release ``TAG`` plus the fork's own changes. The fork's changes
    are everything ``main`` has on top of the last Pollen commit it merged
    (``git diff <merge-base> main``), applied with a three-way merge. Exit 3 on
    conflicts, like ``merge-main``.

``latest-release``
    Print Pollen's newest release tag (vX.Y.Z, no release candidates).

``next-local-tag TAG``
    Print the fork's tag for a Pollen release: ``TAG-local``, or
    ``TAG-local.N`` when that already exists for different code.

Every command writes a short Markdown report to $GITHUB_STEP_SUMMARY.
"""

from __future__ import annotations
import os
import re
import sys
import argparse
import tempfile
import subprocess


UPSTREAM = os.environ.get("UPSTREAM_REMOTE", "upstream")
FORK_MAIN = os.environ.get("FORK_MAIN", "origin/main")
CONFLICT = 3
RELEASE_TAG = re.compile(r"^v(\d+)\.(\d+)\.(\d+)$")


def git(*args: str, check: bool = True) -> str:
    """Run git and return its output."""
    done = subprocess.run(["git", *args], capture_output=True, text=True)
    if check and done.returncode != 0:
        raise SystemExit(f"git {' '.join(args)} failed:\n{done.stdout}{done.stderr}")
    return done.stdout.strip()


def summary(text: str) -> None:
    """Print and append Markdown to the GitHub job summary."""
    print(text)
    target = os.environ.get("GITHUB_STEP_SUMMARY")
    if target:
        with open(target, "a", encoding="utf-8") as fh:
            fh.write(text + "\n")


def output(name: str, value: str) -> None:
    """Set a step output for the workflow."""
    target = os.environ.get("GITHUB_OUTPUT")
    if target:
        with open(target, "a", encoding="utf-8") as fh:
            fh.write(f"{name}={value}\n")


def conflicted_files() -> list[str]:
    """Return the files with unresolved conflicts."""
    return [f for f in git("diff", "--name-only", "--diff-filter=U", check=False).splitlines() if f]


def only_the_lock(side: str) -> bool:
    """When uv.lock is the only conflict, take Pollen's (*side*: "ours" or "theirs") and return True.

    The fork needs no packages of its own: it only moves some of Pollen's to safer versions now and then.
    """
    if conflicted_files() != ["uv.lock"]:
        return False
    git("checkout", f"--{side}", "--", "uv.lock")
    git("add", "uv.lock")
    return True


def report_conflicts(files: list[str], theirs: str, ours: str, what: str) -> None:
    """Explain a conflict: which files, and which of Pollen's commits touched them."""
    base = git("merge-base", ours, theirs, check=False)
    lines = [
        f"### {what}: conflicts",
        "",
        "Pollen changed the same lines as the fork in these files. "
        "Nothing was pushed; open a session to resolve them.",
        "",
    ]
    for f in files:
        lines.append(f"- `{f}`")
        if base:
            log = git("log", "--format=%h %s", f"{base}..{theirs}", "--", f, check=False).splitlines()
            lines += [f"  - Pollen: {entry}" for entry in log[:8]]
    summary("\n".join(lines))
    output("conflicts", " ".join(files))


def merge_main() -> int:
    """Merge Pollen's main into the current branch."""
    theirs = f"{UPSTREAM}/main"
    new = git("log", "--format=%h %s", f"HEAD..{theirs}").splitlines()
    if not new:
        summary("### Pollen's main\nAlready up to date: nothing new from Pollen.")
        output("changed", "false")
        return 0
    done = subprocess.run(
        ["git", "merge", "--no-ff", "--no-edit", "-m", f"Merge Pollen's main ({len(new)} commits)", theirs],
        capture_output=True,
        text=True,
    )
    if done.returncode != 0 and only_the_lock("theirs"):
        git("commit", "-q", "--no-edit")
    elif done.returncode != 0:
        files = conflicted_files()
        git("merge", "--abort", check=False)
        if not files:
            raise SystemExit(done.stdout + done.stderr)
        report_conflicts(files, theirs, "HEAD", "Pollen's main")
        return CONFLICT
    tags = [
        t
        for t in git("tag", "--merged", theirs, "--no-merged", "HEAD^1", check=False).splitlines()
        if RELEASE_TAG.match(t)
    ]
    lines = [f"### Pollen's main: {len(new)} new commits merged cleanly", ""]
    lines += [f"- {c}" for c in new[:60]]
    if len(new) > 60:
        lines.append(f"- … and {len(new) - 60} more")
    if tags:
        lines += ["", "Pollen releases included: " + ", ".join(tags)]
    summary("\n".join(lines))
    output("changed", "true")
    output("count", str(len(new)))
    return 0


def latest_release() -> str:
    """Return Pollen's newest release tag."""
    tags = []
    for line in git("ls-remote", "--tags", UPSTREAM).splitlines():
        name = line.split("refs/tags/")[-1]
        m = RELEASE_TAG.match(name)
        if m:
            tags.append((tuple(int(x) for x in m.groups()), name))
    if not tags:
        raise SystemExit("no release tags found on Pollen's repository")
    return max(tags)[1]


def next_local_tag(tag: str) -> str:
    """Return the fork's tag name for this build of a Pollen release."""
    existing = set(git("tag", "--list", f"{tag}-local*").splitlines())
    if f"{tag}-local" not in existing:
        return f"{tag}-local"
    n = 2
    while f"{tag}-local.{n}" in existing:
        n += 1
    return f"{tag}-local.{n}"


def latest_local_tag(tag: str) -> str | None:
    """Return the newest existing fork tag for a Pollen release, if any."""
    existing = git("tag", "--list", f"{tag}-local*").splitlines()
    if not existing:
        return None

    def rank(name: str) -> int:
        suffix = name.split("-local", 1)[1]
        return int(suffix[1:]) if suffix.startswith(".") else 1

    return max(existing, key=rank)


def release(tag: str) -> int:
    """Put the fork's changes on top of Pollen's release ``tag`` (current branch must be at the tag)."""
    # The fork's changes: from where main last took Pollen's code. When main is already
    # built on this release, that is the release itself (exact); otherwise Pollen's main.
    on_release = subprocess.run(["git", "merge-base", "--is-ancestor", tag, FORK_MAIN]).returncode == 0
    base = git("merge-base", FORK_MAIN, tag if on_release else f"{UPSTREAM}/main")
    with tempfile.NamedTemporaryFile("w", suffix=".patch", delete=False) as fh:
        fh.write(git("diff", "--binary", base, FORK_MAIN) + "\n")
        patch = fh.name
    files = git("diff", "--name-only", base, FORK_MAIN).splitlines()
    done = subprocess.run(["git", "apply", "--3way", "--index", patch], capture_output=True, text=True)
    if done.returncode != 0 and not only_the_lock("ours"):
        bad = conflicted_files() or [
            line.split(": ")[1].split(":")[0]
            for line in done.stderr.splitlines()
            if line.startswith("error: patch failed")
        ]
        git("reset", "--hard", "-q", "HEAD", check=False)
        report_conflicts(bad or ["(see the job log)"], tag, FORK_MAIN, f"Fork changes on Pollen's {tag}")
        print(done.stderr, file=sys.stderr)
        return CONFLICT
    git(
        "-c",
        "user.name=fork-ci",
        "-c",
        "user.email=fork-ci@users.noreply.github.com",
        "commit",
        "-q",
        "-m",
        f"Fork changes on top of Pollen's {tag}\n\n"
        f"The local-first fork's changes (from {FORK_MAIN} {git('rev-parse', '--short', FORK_MAIN)}) "
        f"applied to Pollen's release {tag}.",
    )
    previous = latest_local_tag(tag)
    same = previous is not None and git("rev-parse", f"{previous}^{{tree}}") == git("rev-parse", "HEAD^{tree}")
    output("unchanged", "true" if same else "false")
    output("previous", previous or "")
    if same:
        summary(f"### {tag}: no change\nThe fork's release `{previous}` already has exactly this code.")
        return 0
    summary(
        f"### Fork changes applied to Pollen's {tag}\n\n{len(files)} files changed by the fork, "
        "applied without conflicts."
    )
    return 0


def main() -> int:
    """Run one command."""
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = parser.add_subparsers(dest="cmd", required=True)
    sub.add_parser("merge-main")
    sub.add_parser("latest-release")
    r = sub.add_parser("release")
    r.add_argument("tag")
    n = sub.add_parser("next-local-tag")
    n.add_argument("tag")
    args = parser.parse_args()
    if args.cmd == "merge-main":
        return merge_main()
    if args.cmd == "latest-release":
        print(latest_release())
        return 0
    if args.cmd == "next-local-tag":
        print(next_local_tag(args.tag))
        return 0
    return release(args.tag)


if __name__ == "__main__":
    sys.exit(main())
