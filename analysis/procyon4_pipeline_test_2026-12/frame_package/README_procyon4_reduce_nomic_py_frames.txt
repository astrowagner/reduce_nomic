Procyon_4 frames from reduce_nomic_py (the Python port of the IDL NOMIC reduction), per chop
============================================================================================

LBTI/NOMIC, Procyon, night of 2021-12-20 (folder Procyon_20211220), left aperture, 11.1 um.
These are the exact frames and angles of the KLIP-TPE pipeline test (the "IDL port" run), the
counterpart of the pyNOMIC frames in /mnt/RAID64TB/NOMIC/Procyon_4_pyNOMIC_test.

Files
-----
procyon4_reduce_nomic_py_chopA_frames.fits   chop A: 388 frames, 388 x 660 x 660, float32
procyon4_reduce_nomic_py_chopA_angles.fits   chop A: 388 angles, degrees, float64
procyon4_reduce_nomic_py_chopB_frames.fits   chop B: 388 frames, 388 x 660 x 660, float32
procyon4_reduce_nomic_py_chopB_angles.fits   chop B: 388 angles, degrees, float64
SHA256SUMS                                   checksums of the files here

Frames
------
- In time order, one cube per chop position. Each frame is the median of up to 100 consecutive
  raw frames of that chop position that passed the pre-clean, each divided by its own peak first.
  Bins do not cross the raw data's 1000-row chunks, so a chunk's last bin can hold fewer frames.
- Each frame's peak is 1 (measured: 1.0000 within 20 px of the star in every frame).
- The star is at (x, y) = (329.5, 329.5), 0-based: between pixels, at the geometric center of the
  660 x 660 frame (measured centroid of the median frame: (329.50, 329.50) in both chops).
  Note for VIP: its default center for a 660 px frame is (330, 330), half a pixel off; give
  cxy=(329.5, 329.5) when derotating.
- Every frame holds data within 165.5 px (2.96") of the star. Beyond that, a frame is NaN where it
  has no data (detector edge after registration).

Angles
------
- The parallactic angle of each frame, the mean over the raw frames in its bin: from -26.76
  (chop A) or -26.77 (chop B) to +54.75 deg, 81.5 deg of field rotation, in steps of 0.05 to
  0.50 deg between frames.
- Turning each frame counter-clockwise (x right, y up) by its angle about the star puts north up
  and east left. VIP's cube_derotate with these angles as given does exactly this.

Other numbers
-------------
- Pixel scale 0.0179 arcsec/px; lambda/D = 15.23 px (11.1 um, 8.4 m); PSF FWHM about 15.65 px.
- Chop A and chop B are KLIP-TPE's partitions left_A and left_B.

Where they come from
--------------------
Byte-identical copies of the KLIP-TPE inputs in
/mnt/RAID64TB/NOMIC/Procyon_20211220/klip_tpe/inputs_pipeline_test/:
  Procyon_20211220_left_cube1_all_c660.fits  -> chopA_frames
  Procyon_20211220_left_angles1_all.fits     -> chopA_angles
  Procyon_20211220_left_cube2_all_c660.fits  -> chopB_frames
  Procyon_20211220_left_angles2_all.fits     -> chopB_angles
The pyNOMIC frames KLIP-TPE compared them with (pyNOMIC's preprocessing, with the same frame
selection and bins as these) are in
/mnt/RAID64TB/NOMIC/Procyon_20211220_pyNOMIC_sameframes/klip_tpe/inputs_pipeline_test/.
