# -*- coding: utf-8 -*-
"""Published wearable datasets -> one week-padded npz per sample. See :class:`DatasetLoader`."""

from mhealthdata.datasets.loader import DATASETS, DatasetLoader, UnknownDatasetError, detect

__all__ = ["DATASETS", "DatasetLoader", "UnknownDatasetError", "detect"]
