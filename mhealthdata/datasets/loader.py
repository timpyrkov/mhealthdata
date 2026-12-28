# -*- coding: utf-8 -*-
"""
``DatasetLoader``: point it at a zip or a folder; it finds which dataset that is and runs its pipeline.

>>> from mhealthdata import DatasetLoader
>>> ds = DatasetLoader("~/data/SNYDER/CSV")          # parent folder, a phase folder, or a zip
>>> ds.key, len(ds.samples)
('stanfordcovid', 2241)
>>> data = ds.get_sample_data("A06L7KF")            # npz dict of one participant
>>> run = ds.save("~/out")                          # ~/out/dailynpz/<id>.npz + non-bulk files in ~/out
"""

import warnings

from mhealthdata.datasets.base import open_sources
from mhealthdata.datasets.stanfordcovid import StanfordCovid

# Every supported dataset. Each class detects itself from the member names only.
DATASETS = (StanfordCovid,)


class UnknownDatasetError(ValueError):
    """The input holds no supported dataset."""


def detect(path):
    """
    Key of the dataset in ``path``, or None.

    Parameters
    ----------
    path : str
        Zip file or folder.

    Returns
    -------
    str or None
    """
    sources = open_sources(path)
    try:
        hits = [cls.key for cls in DATASETS if cls.detect(sources)]
    finally:
        for s in sources:
            s.close()
    return hits[0] if len(hits) == 1 else None


class DatasetLoader:
    """
    Open a dataset, detected from the input contents.

    The input can be a zip, its unpacked folder, or a folder that holds them (the zips directly
    inside a folder are looked at too). An unknown input gives a warning and an
    :class:`UnknownDatasetError`.

    Parameters
    ----------
    path : str
        Zip file or folder.

    Attributes
    ----------
    key, name : str
        Dataset id (``stanfordcovid``) and its full name.
    samples : list of str
        Sample ids.
    """

    def __init__(self, path):
        """Find the dataset and index its samples."""
        self.path = path
        sources = open_sources(path)
        hits = [cls for cls in DATASETS if cls.detect(sources)]
        if len(hits) != 1:
            for s in sources:
                s.close()
            known = ", ".join(f"{c.key} ({c.name})" for c in DATASETS)
            if hits:
                msg = f"{path}: more than one dataset matches ({', '.join(c.key for c in hits)})"
            else:
                msg = f"{path}: unrecognized dataset. Supported: {known}"
            warnings.warn(msg, stacklevel=2)
            raise UnknownDatasetError(msg)
        self.dataset = hits[0](sources)

    @property
    def key(self):
        """Dataset id."""
        return self.dataset.key

    @property
    def name(self):
        """Dataset name."""
        return self.dataset.name

    @property
    def samples(self):
        """Sample ids."""
        return self.dataset.samples

    def get_sample_data(self, sample, dtype="uint8"):
        """
        npz dict of one sample: ``idate``, ``steps`` (always), ``sleep`` / ``bpm`` when present, ``metadata``.

        Parameters
        ----------
        sample : str
            One of :attr:`samples`.
        dtype : {"uint8", "uint16"}, default "uint8"
            Type of ``steps``, ``bpm``, ``rhr``, ``hrv`` and ``weight``. ``sleep`` is uint8.

        Returns
        -------
        dict or None
            None when the sample has no data at all.
        """
        if sample not in self.dataset.files:
            raise KeyError(f"unknown sample {sample!r}")
        return self.dataset.sample_data(sample, dtype)[0]

    def save(self, out_dir, dtype="uint8", samples=None, progress=False):
        """
        Write one npz per sample to ``out_dir/dailynpz/`` and copy the non-bulk files to ``out_dir``.

        Parameters
        ----------
        out_dir : str
            Output folder.
        dtype : {"uint8", "uint16"}, default "uint8"
            Type of ``steps``, ``bpm``, ``rhr``, ``hrv`` and ``weight``. ``sleep`` is uint8.
        samples : sequence of str, optional
            Only these samples (non-bulk files are then not copied).
        progress : bool, default False
            Show a progress bar.

        Returns
        -------
        dict
            Summary of the run.
        """
        return self.dataset.save(out_dir, dtype=dtype, samples=samples, progress=progress)

    def close(self):
        """Close the zips."""
        self.dataset.close()

    def __enter__(self):
        """Context manager."""
        return self

    def __exit__(self, *exc):
        """Close on exit."""
        self.close()

    def __repr__(self):
        """Dataset and path."""
        return f"DatasetLoader({self.key!r}, {self.path!r}, {len(self.samples)} samples)"
