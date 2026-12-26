"""Stage 1: download FAOSTAT tea (CC BY 4.0), NASA POWER weather and NOAA ONI into data/raw"""
import helpers as h

h.download_all()
print("raw data ready in", h.RAW)