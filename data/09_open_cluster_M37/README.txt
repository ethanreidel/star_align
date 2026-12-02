OriginStack sample session: Messier 37
============================================================

A rich open cluster: hundreds of stars per frame.

What this is
  45 raw light frames of 30 s (22 min), captured on 2025-12-11 with a Celestron Origin
  (Origin178 colour sensor, 6-inch f/2.2 RASA, 3056 x 2048 Bayer FITS)
  Filter setting in the headers: Clear
  Sensor temperature about 26-26 C. The frames are the best of the session by
  quality score, one from each of 45 consecutive time bins, so they cover the whole night.
  The session's own dark, flat and bias frames and the capture app's info.json are included.

Privacy
  The observer's location (latitude, longitude, altitude, GPS and airmass), the capture app's
  session id and the camera's serial number were removed from the FITS headers and json files.
  Pixel data is unchanged. The capture date and time, the target's coordinates and the mount
  orientation were kept.

Stack it (OriginStack 2.21, https://originstack.site)
  python originstack.py -d "09_open_cluster_M37" -o stack.fits
  With OriginStack 2.21 on this data: 45 of 45 frames accepted; median star width in the frames about 6.8 px.
  The record on Zenodo also holds the preview that run produced (the file ending _expected_result.jpg).

Licence: CC BY 4.0 (https://creativecommons.org/licenses/by/4.0/). Credit: OriginStack.
