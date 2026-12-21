"""Versioned staging deployments. Readers resolve current once per load."""

import fcntl
import os
import shutil
from contextlib import contextmanager
from pathlib import Path
from uuid import uuid4


@contextmanager
def locked(root):
    if root.is_symlink():
        raise ValueError("release directory cannot be a symlink")
    root.mkdir(parents=True, exist_ok=True)
    with (root / ".rsi.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        yield


def target(root, name):
    link = root / name
    if link.is_symlink():
        value = os.readlink(link)
        if (
            Path(value).name != value
            or not value.startswith("release-")
            or not (root / value).is_dir()
            or (root / value).is_symlink()
        ):
            raise ValueError(f"invalid {name} release pointer")
        return value
    if link.exists():
        raise ValueError(f"refusing to overwrite {link}")
    return None


def switch(root, name, value):
    if value is None:
        (root / name).unlink(missing_ok=True)
        return
    temp = root / (".link-" + uuid4().hex)
    temp.symlink_to(value, target_is_directory=True)
    os.replace(temp, root / name)


def publish(root, source, health, baseline=None):
    with locked(root):
        old = target(root, "current")
        target(root, "previous")
        if old is None and baseline is not None:
            old = "release-" + uuid4().hex
            shutil.copytree(baseline, root / old)
            # The baseline was already checked before this transaction.
            switch(root, "current", old)
        release = "release-" + uuid4().hex
        shutil.copytree(source, root / release, symlinks=True)
        switch(root, "current", release)
        try:
            health((root / "current").resolve())
            switch(root, "previous", old)
        except BaseException:
            switch(root, "current", old)
            raise
        return release


def rollback(root):
    with locked(root):
        old = target(root, "previous")
        if not old:
            raise ValueError("no previous verified release")
        current = target(root, "current")
        switch(root, "current", old)
        switch(root, "previous", current)
        return old
