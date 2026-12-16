"""Which end of the animal is its head, and the smoothed trajectory every output is cut from.

``axis`` finds the body's long axis from the segmented pixels, modulo 180 degrees, and keeps it
continuous from frame to frame. ``flip`` builds the head and tail network's five-channel crop around
the animal and runs the network, which says how likely the head lies along the axis rather than
opposite it. ``hmm`` turns the axis and those probabilities, over the whole recording, into a 360
degree heading per frame. ``smooth`` smooths the heading and the centroid, warps each frame's crop
once to the smoothed position and heading, and recomputes the scalars from the smoothed trajectory.

Importing this package imports none of its modules, so it has no side effects.
"""
