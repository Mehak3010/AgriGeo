"""Unit tests for spectral-index maths and cloud masking / weak labels."""

from __future__ import annotations

import numpy as np
import pytest

from agrigeo.config import load_settings
from agrigeo.spectral_indices import (
    NODATA_LABEL,
    label_distribution,
    msavi2,
    ndvi,
    ndwi,
    valid_mask,
    weak_supervision_labels,
)


@pytest.fixture(scope="module")
def thresholds():
    return load_settings().thresholds


def test_ndvi_known_value():
    nir = np.array([0.8], dtype=np.float32)
    red = np.array([0.2], dtype=np.float32)
    assert ndvi(nir, red) == pytest.approx([0.6], abs=1e-5)


def test_ndvi_zero_denominator_is_nan():
    out = ndvi(np.zeros(3, dtype=np.float32), np.zeros(3, dtype=np.float32))
    assert np.isnan(out).all()


def test_ndvi_range_and_scale_invariance():
    nir = np.array([8000.0], dtype=np.float32)
    red = np.array([2000.0], dtype=np.float32)
    assert ndvi(nir, red) == pytest.approx([0.6], abs=1e-5)


def test_ndwi_signs():
    wet = ndwi(np.array([0.5], np.float32), np.array([0.1], np.float32))
    dry = ndwi(np.array([0.2], np.float32), np.array([0.5], np.float32))
    assert wet[0] == pytest.approx(2 / 3, abs=1e-5)
    assert dry[0] < 0


def test_msavi2_known_value():
    out = msavi2(np.array([0.5], np.float32), np.array([0.1], np.float32))
    assert out[0] == pytest.approx((2 - np.sqrt(0.8)) / 2, abs=1e-6)


def test_valid_mask_combines_arrays_and_extra():
    a = np.array([1.0, np.nan, 3.0])
    b = np.array([1.0, 2.0, np.nan])
    mask = valid_mask(a, b)
    assert mask.tolist() == [True, False, False]
    assert valid_mask(a, extra=np.array([True, True, True])).tolist() == [True, False, True]


def test_weak_labels_three_classes(thresholds):
    ndvi_arr = np.array([0.10, 0.60, 0.30], dtype=np.float32)
    ndwi_arr = np.array([0.00, 0.10, -0.10], dtype=np.float32)
    labels = weak_supervision_labels(ndvi_arr, ndwi_arr, thresholds)
    assert labels.tolist() == [0, 1, 2]


def test_weak_labels_moisture_stress_overrides_healthy_ndvi(thresholds):
    # High NDVI but strongly negative NDWI -> moisture-stressed crop (class 2).
    labels = weak_supervision_labels(
        np.array([0.50], np.float32), np.array([-0.10], np.float32), thresholds
    )
    assert labels.tolist() == [2]


def test_weak_labels_unclassified_becomes_nodata(thresholds):
    # NDVI 0.50 with NDWI between -0.05 and 0 matches no bucket -> nodata.
    labels = weak_supervision_labels(
        np.array([0.50], np.float32), np.array([-0.02], np.float32), thresholds
    )
    assert labels.tolist() == [NODATA_LABEL]


def test_cloud_mask_forces_nodata(thresholds):
    ndvi_arr = np.array([0.60, 0.60], dtype=np.float32)
    ndwi_arr = np.array([0.10, 0.10], dtype=np.float32)
    cloud = np.array([False, True])
    labels = weak_supervision_labels(ndvi_arr, ndwi_arr, thresholds, mask=~cloud)
    assert labels.tolist() == [1, NODATA_LABEL]


def test_label_distribution(thresholds):
    ndvi_arr = np.array([0.10, 0.60, 0.30, 0.50], dtype=np.float32)
    ndwi_arr = np.array([0.00, 0.10, -0.10, -0.02], dtype=np.float32)
    labels = weak_supervision_labels(ndvi_arr, ndwi_arr, thresholds)
    dist = label_distribution(labels)
    assert dist["non_cropland"] == 1
    assert dist["healthy_vegetation"] == 1
    assert dist["stressed_crop"] == 1
    assert dist["nodata"] == 1
