"""The reference head every job is normalised to.

All stages work in reference-head units: the target is scaled by K so that its head skin has the width (x) and depth
(y) of the reference head, and the millimetre rules of the stages (search radii, offsets, clearances) keep the meaning
they were tuned with. The export divides by K, so the fitted hair comes out in the target's own units.

The reference head is z up, faces -y, about 1.6 m tall (its eyes sit near z = 1.40).
"""

# width (x) and depth (y) of the reference head skin, metres
HEAD_WIDTH = 0.170732
HEAD_DEPTH = 0.191396

# reference eye/lash top (z) and front (y): the face-clear band follows the target's eyes by the offset from these
EYE_TOP_Z = 1.401145
EYE_FRONT_Y = -0.052135
# face-clear search band on the reference head: hair in front of y < BAND_Y_MAX, between BAND_Z_LO and BAND_Z_HI
BAND_Y_MAX = 0.02
BAND_Z_LO = 1.33
BAND_Z_HI = 1.46
