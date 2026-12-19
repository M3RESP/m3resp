"""Check the files that a range of commits adds to the repository.

The check fails when a new or changed file:

1. is larger than the size limit (Jupyter notebooks, ``.ipynb``, have no
   size limit, because the project keeps their outputs),
2. is a data file (a path that .gitattributes gives to Git LFS) that git
   stores as a normal file, or
3. is a data file that .gitignore lists, such as tests/data/TestPS3.txt.
   .gitignore lists the real recordings that stay on your own disk.

Git keeps each file of each commit in the history, also when a later commit
removes the file. For this reason the check reads every commit in the range.

Run it from the root of the repository:

    python .github/scripts/check_data_files.py origin/main HEAD --max-size-kb 1024
"""

from __future__ import annotations

import argparse
import subprocess
import sys
from dataclasses import dataclass
from pathlib import PurePosixPath

# A Git LFS pointer is a small text file that starts with this line.
# Pointer files are about 130 bytes, so a file above 1024 bytes is never a pointer.
LFS_POINTER_START = b"version https://git-lfs.github.com/spec/v1"
LFS_POINTER_MAX_BYTES = 1024

# File types that have no size limit.
NO_SIZE_LIMIT_SUFFIXES = {".ipynb"}


@dataclass(frozen=True)
class NewFile:
    """One file version that the commit range adds.

    Attributes:
        path (str): Path of the file in the repository.
        blob_id (str): Git object id of the file content.
        size_bytes (int): Size of the file content as git stores it, in bytes.
    """

    path: str
    blob_id: str
    size_bytes: int


def run_git(args: list[str], stdin: bytes | None = None) -> bytes:
    """Run a git command and return its output.

    Args:
        args (list[str]): Arguments that follow ``git``.
        stdin (bytes | None): Text to send to the command input.

    Returns:
        bytes: The standard output of the command.

    Raises:
        subprocess.CalledProcessError: If git stops with an error.
    """
    result = subprocess.run(
        ["git", *args], input=stdin, capture_output=True, check=True
    )
    return result.stdout


def find_new_files(base: str, head: str) -> list[NewFile]:
    """List each file version that is in ``head`` and in none of the commits of ``base``.

    Args:
        base (str): The commit to compare with, for example the main branch.
        head (str): The last commit to check.

    Returns:
        list[NewFile]: The file versions that the commits ``base..head`` add.
    """
    objects = run_git(["rev-list", "--objects", f"{base}..{head}"])
    details = run_git(
        ["cat-file", "--batch-check=%(objecttype) %(objectname) %(objectsize) %(rest)"],
        stdin=objects,
    )
    new_files = []
    for line in details.decode().splitlines():
        parts = line.split(" ", 3)
        # Commits and the top folder have no path, so they give 3 parts.
        if len(parts) == 4 and parts[0] == "blob":
            new_files.append(
                NewFile(path=parts[3], blob_id=parts[1], size_bytes=int(parts[2]))
            )
    return new_files


def find_lfs_paths(paths: list[str]) -> set[str]:
    """Return the paths that .gitattributes gives to Git LFS.

    Args:
        paths (list[str]): Paths in the repository.

    Returns:
        set[str]: The paths with the attribute ``filter=lfs``.
    """
    output = run_git(
        ["check-attr", "-z", "--stdin", "filter"], stdin="\0".join(paths).encode()
    )
    # The output has three fields per path: path, attribute name, value.
    fields = output.decode().split("\0")
    return {fields[i] for i in range(0, len(fields) - 2, 3) if fields[i + 2] == "lfs"}


def find_ignored_paths(paths: list[str]) -> set[str]:
    """Return the paths that .gitignore lists.

    Args:
        paths (list[str]): Paths in the repository.

    Returns:
        set[str]: The paths that .gitignore lists, also when git tracks them.

    Raises:
        subprocess.CalledProcessError: If git stops with an error.
    """
    result = subprocess.run(
        ["git", "check-ignore", "--no-index", "-z", "--stdin"],
        input="\0".join(paths).encode(),
        capture_output=True,
        check=False,
    )
    # Exit code 1 means that .gitignore lists none of the paths.
    if result.returncode not in (0, 1):
        raise subprocess.CalledProcessError(
            result.returncode, result.args, stderr=result.stderr
        )
    return {path for path in result.stdout.decode().split("\0") if path}


def is_lfs_pointer(new_file: NewFile) -> bool:
    """Tell if the file content is a Git LFS pointer.

    Args:
        new_file (NewFile): The file version to read.

    Returns:
        bool: True if git stores a Git LFS pointer for this file.
    """
    if new_file.size_bytes > LFS_POINTER_MAX_BYTES:
        return False
    content = run_git(["cat-file", "blob", new_file.blob_id])
    return content.startswith(LFS_POINTER_START)


def find_problems(
    new_files: list[NewFile], max_size_bytes: int
) -> list[tuple[str, str]]:
    """Check each new file against the three rules.

    Args:
        new_files (list[NewFile]): The file versions to check.
        max_size_bytes (int): The largest file size that git may store, in bytes.

    Returns:
        list[tuple[str, str]]: One ``(path, message)`` pair per problem.
    """
    paths = [new_file.path for new_file in new_files]
    lfs_paths = find_lfs_paths(paths)
    ignored_paths = find_ignored_paths(paths)
    limit_mb = max_size_bytes / 1e6

    problems = []
    for new_file in new_files:
        path = new_file.path
        if path in lfs_paths and path in ignored_paths:
            message = (
                f"{path} is a recording that .gitignore keeps on your own disk. "
                "Remove it from all commits of this branch, because git keeps old commits."
            )
        elif path in lfs_paths and not is_lfs_pointer(new_file):
            message = (
                f"{path} is a data file, but git stores it as a normal file. "
                "Run 'git lfs install', then add and commit the file again."
            )
        elif (
            new_file.size_bytes > max_size_bytes
            and PurePosixPath(path).suffix not in NO_SIZE_LIMIT_SUFFIXES
        ):
            size_mb = new_file.size_bytes / 1e6
            message = (
                f"{path} is {size_mb:.1f} MB, above the limit of {limit_mb:.1f} MB. "
                "Put test data in tests/data (Git LFS stores it), or keep the file "
                "on your own disk."
            )
        else:
            continue
        problems.append((path, message))
    return problems


def main() -> int:
    """Check the commit range given on the command line.

    Returns:
        int: 0 if all files pass, 1 if one or more files fail.
    """
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("base", help="Commit to compare with, for example origin/main.")
    parser.add_argument("head", help="Last commit to check, for example HEAD.")
    parser.add_argument(
        "--max-size-kb",
        type=int,
        default=1024,
        help="Largest file size that git may store, in kilobytes (default: 1024).",
    )
    args = parser.parse_args()

    new_files = find_new_files(args.base, args.head)
    problems = find_problems(new_files, max_size_bytes=args.max_size_kb * 1024)

    print(f"Checked {len(new_files)} new file versions in {args.base}..{args.head}.")
    for path, message in problems:
        # GitHub shows lines in this form as errors on the pull request page.
        print(f"::error file={path}::{message}")
    if problems:
        print(f"{len(problems)} file(s) failed the check.")
        return 1
    print("All files passed.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
