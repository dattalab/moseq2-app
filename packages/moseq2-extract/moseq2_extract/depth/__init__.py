"""The depth extraction: finds the animal in each frame of a depth recording and crops it.

Stage 1 runs once per recording: ``reader`` opens the recording and samples frames across it,
``intrinsics`` resolves the camera's lens and checks the depth units, ``background`` builds the
empty arena from the samples, ``geometry`` finds the floor plane and the arena, ``roi3d`` and
``grid`` build the 3D arena membership test and the segmenter's grid, and ``stage1`` puts them
together; ``probe`` then measures the animal on the background samples, and everything
size-dependent follows from it. Per frame, ``drift`` tracks the floor's slow depth drift and
``heights`` turns the depth frame into signed heights above the background; ``segment`` runs the
segmenter over the whole arena or a window around the animal, ``track`` chooses the animal and
schedules the passes, ``holes`` fills the heights missing around it and ``crop`` cuts its crops.
``models`` holds the trained networks, whose fixed constants are in ``model_contract``;
``timestamps`` reads each frame's time. ``types`` holds the records the stages pass to one another.
``cable`` is the cabled track: the cable model, the animal's crop with the cable marked in it, and
the repair of the body under the cable.

Importing this package imports none of its modules, so it has no side effects.
"""
