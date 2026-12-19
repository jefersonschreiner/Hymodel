# Validation and Input Verification Functions

import numbers

import numpy as np

__all__ = [
    "check_positive",
    "check_positive_int",
    "check_range",
    "check_array",
]


def check_positive(value, name):
    # Check that a scalar is a real number and strictly positive
    if isinstance(value, bool) or not isinstance(value, numbers.Real):
        raise TypeError(f"{name} must be a real number. Got {type(value).__name__}.")
    if value <= 0:
        raise ValueError(f"{name} must be positive. Got {value}.")
    return value


def check_positive_int(value, name):
    # Check that a value is a strictly positive integer.
    # Floats with an integer value (e.g. 120.0) are accepted and converted.
    if isinstance(value, bool) or not isinstance(value, numbers.Real):
        raise TypeError(f"{name} must be an integer. Got {type(value).__name__}.")
    if int(value) != value:
        raise ValueError(f"{name} must be a whole number. Got {value}.")
    if value <= 0:
        raise ValueError(f"{name} must be positive. Got {value}.")
    return int(value)


def check_range(value, min_value, max_value, name):
    # Check if a value is within a specified range
    if not (min_value <= value <= max_value):
        raise ValueError(f"{name} must be between {min_value} and {max_value}. Got {value}.")
    return value


def check_array(arr, name, allow_nan=False):
    # Convert to a float numpy array; reject empty arrays and (optionally) NaNs
    arr = np.asarray(arr, dtype=float)
    if arr.size == 0:
        raise ValueError(f"{name} must not be empty.")
    if not allow_nan and np.any(np.isnan(arr)):
        raise ValueError(f"{name} must not contain NaN values.")
    return arr
