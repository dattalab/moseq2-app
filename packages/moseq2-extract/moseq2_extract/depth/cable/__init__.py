"""The cabled track: finding a mouse that wears a cable or an implant, and repairing what the cable hides.

The untethered track's segmenter sees a cable lying over the mouse's back as part of the mouse. The
cabled track adds a second network over a window around the animal and five frames of context, which
separates the body from the cable, and a statistical repair that fills in the body surface under the
cable from the recording's own clean frames.

Per frame, in recording order:

1. ``track``: the tracker packs each frame's segmenter height and validity channels on the arena
   grid, over the whole arena when it runs the coarse locator (the segmenter over the whole arena,
   every 60 frames and whenever it has lost the animal) and otherwise over a square around where it
   predicts the animal (``CableTracker``).
2. ``refiner``: the channels at frame offsets -6, -3, 0, +3 and +6 are cut to a 128-pixel window
   around the animal and run through the cable model. It says, per window pixel, how likely the pixel
   is body, how likely it is cable, and how tall the body under it would be.
3. ``select``: the body logits are thresholded and the connected component that is the animal is
   chosen (``select_component``), against a running median of the animal's area (``ReferenceArea``).
   Its uniform silhouette gives the centroid and the body axis (``silhouette_moments``), and moves
   the tracker's prediction.
4. ``frame``: the 80-pixel crop around the centroid, rotated to the axis, at the animal's depth:
   the heights as measured, the heights with the cable's pixels replaced by the height prior, and
   which crop pixels are body, cable, seed cable and cable outside the body (``CabledFrame``), with
   the per-frame scalars the repair's fit reads.

Over the whole recording, once heading has decided which way each crop faces:

5. ``repair``: a probabilistic PCA of the body surface, fitted on up to 2,500 clean frames
   (``fit_repair_model``), fills in the pixels under the cable with temporal coupling, a mixture of
   posture-specific local models and a screened Poisson stitch, slab by slab (``repair_slab``).
6. ``striation``: after the smoothing warp, ridges and trenches the cable left on the body that the
   temporal median does not share are blended away and thin transient stubs are trimmed, slab by slab
   with two frames of halo (``clean_striation_slab``).

The cabled track is for mice: ``refiner.require_mouse_scale`` refuses a rat-scale recording.

Importing this package imports none of its modules.
"""
