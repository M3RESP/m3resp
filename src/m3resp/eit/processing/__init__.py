"""EIT calculations.

``global_impedance`` sums the pixels of each EIT image into one waveform.
``regional_impedance`` and ``functional_impedance`` sum only the pixels inside
a ``PixelMask``. ``detect_rates`` finds the breathing rate and the heart rate
of the pixel impedance, and ``find_breaths`` finds the breaths of an impedance
waveform. ``breaths_from_device_marks`` makes breaths from the breath minima
and maxima that a Draeger or Timpel device marks. ``mdn_filter`` removes the heart signal from EIT data.
``tidal_impedance_variation`` and ``end_expiratory_lung_impedance`` give the
TIV and the EELI of each breath of an impedance waveform, and
``pixel_tidal_impedance_variation`` and ``pixel_end_expiratory_lung_impedance``
give one map of TIV or EELI values per breath, one value for each pixel.
``find_pixel_breaths`` finds the breaths of each pixel from the global
breaths. ``mean_breath_image`` gives the mean pixel TIV or pixel amplitude over
the breaths in a time window, for example the minute image. ``butterworth_filter_pixels`` filters each pixel of the pixel impedance along time with a
Butterworth filter. ``preprocess_eit_recording`` runs
these calculations in one call on a loaded recording. ``timing_error_flag``
gives a quality flag for the frames of the file with a timing error.
"""

from m3resp.eit.processing.breath_detection import (
    BreathDetectionSettings,
    find_breaths,
)
from m3resp.eit.processing.butterworth import (
    MAX_EIT_BUTTERWORTH_ORDER,
    butterworth_filter_pixels,
)
from m3resp.eit.processing.device_breaths import breaths_from_device_marks
from m3resp.eit.processing.eeli import (
    end_expiratory_lung_impedance,
    pixel_end_expiratory_lung_impedance,
)
from m3resp.eit.processing.impedance import (
    functional_impedance,
    global_impedance,
    regional_impedance,
)
from m3resp.eit.processing.mdn_filter import mdn_filter
from m3resp.eit.processing.mean_breath_image import mean_breath_image
from m3resp.eit.processing.pixel_breath import find_pixel_breaths
from m3resp.eit.processing.preprocess import preprocess_eit_recording
from m3resp.eit.processing.quality import timing_error_flag
from m3resp.eit.processing.rate_detection import (
    RateDetectionSettings,
    detect_rates,
)
from m3resp.eit.processing.tidal_impedance_variation import (
    TIV_METHODS,
    pixel_tidal_impedance_variation,
    tidal_impedance_variation,
)

__all__ = [
    "MAX_EIT_BUTTERWORTH_ORDER",
    "TIV_METHODS",
    "BreathDetectionSettings",
    "RateDetectionSettings",
    "breaths_from_device_marks",
    "butterworth_filter_pixels",
    "detect_rates",
    "end_expiratory_lung_impedance",
    "find_breaths",
    "find_pixel_breaths",
    "functional_impedance",
    "global_impedance",
    "mdn_filter",
    "mean_breath_image",
    "pixel_end_expiratory_lung_impedance",
    "pixel_tidal_impedance_variation",
    "preprocess_eit_recording",
    "regional_impedance",
    "tidal_impedance_variation",
    "timing_error_flag",
]
