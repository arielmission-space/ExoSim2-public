"""
Results kept in memory for the life of a process.

Some products depend only on the instrument configuration, not on the source
or the target: the PRF tables of a channel
(:func:`~exosim.utils.prf.cached_tables`) or the curves of an optical element
(:class:`~exosim.tasks.load.load_optical_element.LoadOpticalElement`). In a run
over many targets they would be computed again, with the same result, for each
of them. :class:`ProcessCache` keeps them; :func:`content_digest` and
:func:`file_signature` describe the inputs they depend on. Every process, such
as every worker of a pool, has its own cache.
"""

import hashlib
import os
import threading
import weakref
from collections import OrderedDict

import astropy.units as u
import numpy as np

_ALL = weakref.WeakSet()


def _reset_locks():
    # a forked child must not inherit a lock held by another thread
    for cache in _ALL:
        cache._lock = threading.RLock()


if hasattr(os, "register_at_fork"):
    os.register_at_fork(after_in_child=_reset_locks)


class ProcessCache:
    """
    Least-recently-used cache, bounded in entries and in bytes.

    Parameters
    ----------
    size: callable
        function that gives the bytes taken by a value

    Examples
    --------
    >>> cache = ProcessCache(size=len)
    >>> cache.get(
    ...     "a", lambda: "built", max_entries=4, max_bytes=100
    ... )
    'built'
    >>> cache.get(
    ...     "a", lambda: "not called", max_entries=4, max_bytes=100
    ... )
    'built'
    >>> cache.info()
    {'entries': 1, 'bytes': 5, 'hits': 1, 'misses': 1}
    """

    def __init__(self, size):
        self._size = size
        self._entries = OrderedDict()
        self._lock = threading.RLock()
        self._stats = {"hits": 0, "misses": 0}
        _ALL.add(self)

    def get(self, key, builder, max_entries, max_bytes):
        """
        The value of a key, built with ``builder()`` when missing.

        The lock is not held while building: two threads that miss the same
        key at the same time both build it. If ``builder`` raises, nothing is
        kept.

        Parameters
        ----------
        key: hashable
            key of the value
        builder: callable
            function without arguments that returns the value
        max_entries: int
            entries kept, the least recently used go first
        max_bytes: int
            bytes kept; the newest entry stays even if it alone takes more

        Returns
        -------
        object
            the value. It is shared, it must not be modified.
        """
        with self._lock:
            if key in self._entries:
                self._entries.move_to_end(key)
                self._stats["hits"] += 1
                return self._entries[key]
            self._stats["misses"] += 1
        value = builder()
        with self._lock:
            self._entries[key] = value
            self._entries.move_to_end(key)
            while len(self._entries) > 1 and (
                len(self._entries) > max_entries or self._bytes() > max_bytes
            ):
                self._entries.popitem(last=False)
        return value

    def _bytes(self):
        return sum(self._size(v) for v in self._entries.values())

    def clear(self):
        """Empties the cache and resets its counters."""
        with self._lock:
            self._entries.clear()
            self._stats.update(hits=0, misses=0)

    def info(self) -> dict:
        """Entries, bytes, hits and misses of the cache of this process."""
        with self._lock:
            return {
                "entries": len(self._entries),
                "bytes": self._bytes(),
                **self._stats,
            }


def cache_option(value, name) -> bool:
    """
    Reads a yes/no option that enables a cache.

    Parameters
    ----------
    value: bool or str
        value from the configuration
    name: str
        name of the option, for the error message

    Returns
    -------
    bool

    Raises
    ------
    ValueError
        if a text is neither true nor false

    Examples
    --------
    >>> cache_option("False", "<cache>")
    False
    """
    if isinstance(value, str):
        text = value.strip().lower()
        if text in ("false", "0", "no", "off"):
            return False
        if text in ("true", "1", "yes", "on"):
            return True
        raise ValueError(f"{name} must be True or False, got {value!r}")
    return bool(value)


def file_signature(filename):
    """Path, size and modification time of a file (the path only if missing)."""
    path = os.path.realpath(os.path.expanduser(str(filename).strip()))
    try:
        stat = os.stat(path)
    except OSError:
        return (path,)
    return (path, stat.st_size, stat.st_mtime_ns)


class _NoDigestError(Exception):
    """The content holds an object that cannot be described exactly."""


def content_digest(value):
    """
    Hash of the exact content of a value.

    Numbers and arrays are taken bit for bit, with their type, shape, unit and
    mask, and dictionaries, sequences and tables item by item, in their order.
    The metadata of a table are left out. Files are not opened: add their
    :func:`file_signature` to the value.

    Parameters
    ----------
    value: object
        dictionaries, sequences, tables, arrays, quantities, numbers, text or
        ``None``, nested as needed

    Returns
    -------
    str or None
        the hash, or ``None`` if the value holds any other object. Its text
        could be the same for different contents, so it cannot be a key.

    Examples
    --------
    >>> content_digest({"T": 60 * u.K}) == content_digest(
    ...     {"T": 60 * u.K}
    ... )
    True
    >>> content_digest({"T": 60 * u.K}) == content_digest(
    ...     {"T": 61 * u.K}
    ... )
    False
    >>> content_digest(object()) is None
    True
    """
    digest = hashlib.sha256()
    try:
        _feed(digest, value)
    except _NoDigestError:
        return None
    return digest.hexdigest()


def _feed(digest, value):
    def add(tag, content=b""):
        # the length keeps neighbouring items apart
        digest.update(f"{tag}:{len(content)}:".encode())
        digest.update(content)

    if isinstance(value, np.ndarray):
        mask = getattr(value, "mask", None)
        array = np.asarray(getattr(value, "unmasked", value))
        if array.dtype.hasobject:
            raise _NoDigestError
        add("array", f"{array.dtype.descr}{array.shape}".encode())
        add("unit", str(getattr(value, "unit", None)).encode())
        add("data", array.tobytes())
        if mask is not None:
            add("mask", np.broadcast_to(mask, array.shape).tobytes())
    elif value is None or isinstance(value, bool | int | float | complex | str | bytes):
        add(type(value).__name__, repr(value).encode())
    elif isinstance(value, np.generic):
        _feed(digest, np.asarray(value))
    elif isinstance(value, u.UnitBase):
        add("unit", str(value).encode())
    elif hasattr(value, "colnames"):
        add("table", str(len(value.colnames)).encode())
        for name in value.colnames:
            add("column", name.encode())
            _feed(digest, value[name])
    elif isinstance(value, dict):
        add("dict", str(len(value)).encode())
        for key, item in value.items():
            _feed(digest, key)
            _feed(digest, item)
    elif isinstance(value, list | tuple):
        add(type(value).__name__, str(len(value)).encode())
        for item in value:
            _feed(digest, item)
    else:
        raise _NoDigestError
