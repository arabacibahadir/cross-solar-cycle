"""Project-wide constants. Every value here is copied from the design spec."""

THRESHOLDS_G: tuple[int, ...] = (50, 100, 250, 500)
MIN_COMPONENT_PX = 14
DILATION_SIZE = 4
FLUX_KEEP_FRACTION = 0.95
IMAGE_SIZE = 128
RAW_CLIP_G = 2000.0
MAX_ABS_LON_DEG = 70.0
FORECAST_HORIZON_H = 24
# NOAA's operational GOES-13/15 XRS fluxes (and so the SWPC report classes) carry a 0.7 scaling factor; GOES-16/18 do
# not. SWPC made GOES-16 its primary XRS source on 2019-12-09, so classes of flares peaking before that day are
# divided by the scaling to get true flux.
GOES_LEGACY_SCALING = 0.7
GOES_UNSCALED_FROM = "2019-12-09"
SPLIT_YEARS: dict[str, tuple[int, int]] = {
    "train": (2011, 2014),
    "val": (2015, 2016),
    "test": (2022, 2025),
}
# Additional test period around solar minimum, kept in its own data root with the split name "test".
MINIMUM_YEARS: tuple[int, int] = (2017, 2021)
NON_FLARING_SAMPLE_RATIO = 2  # non-flaring HARPs sampled per flaring HARP (train/val only)
JSOC_SERIES = "hmi.sharp_cea_720s"
JSOC_SEGMENT = "magnetogram"
DRIVE_ROOT = "/content/drive/MyDrive/mtf-solarnet"
