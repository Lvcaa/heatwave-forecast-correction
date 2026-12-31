import pandas as pd

from ext_weather.stations import parse_ecad, parse_noaa


# Suspect (1) and missing (9) ECA&D readings are dropped; values are tenths of a degree.
def test_parse_ecad_keeps_only_valid_readings():
    text = ("Some header, with commas\n\n STAID, SOUID,    DATE,   TX, Q_TX\n"
            "    33, 100,20250701,  345,    0\n"
            "    33, 100,20250702,  900,    1\n"
            "    33, 100,20250703,-9999,    9\n")
    result = parse_ecad(text)
    assert result.to_dict() == {pd.Timestamp("2025-07-01"): 34.5}


# Only maximum temperatures without a NOAA quality flag are kept.
def test_parse_noaa_keeps_only_valid_maximum_temperatures():
    text = ("SZ1,20250701,TMAX,301,,,S,\n"
            "SZ1,20250701,TMIN,150,,,S,\n"
            "SZ1,20250702,TMAX,999,,X,S,\n")
    assert parse_noaa(text).to_dict() == {pd.Timestamp("2025-07-01"): 30.1}
