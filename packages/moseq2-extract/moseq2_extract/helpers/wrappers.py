"""The video utilities: compressing a raw recording and copying a range of a recording's frames.

``convert_raw_to_avi_wrapper`` (``moseq2 standalone convert-raw-to-avi``, and
extraction's ``compress``) and ``copy_slice_wrapper`` (``moseq2 standalone
copy-slice``) copy frames batch by batch (``_copy_frames``), check the copy
against the original frame by frame, and report through
``moseq2_common.report``'s current reporter: status lines, and progress bars
for the batch loops.
"""

import os
from os.path import basename, dirname, exists, join, splitext

import numpy as np

from moseq2_common.project import OverwriteNeeded
from moseq2_common.report import current, iterate
from moseq2_extract.io.video import get_movie_info, load_movie_data, write_frames
from moseq2_extract.util import gen_batch_sequence


def _copy_frames(
    input_file,
    output_file,
    frame_batches,
    fps,
    delete,
    threads,
    mapping,
    avi_encode=True,
):
    """
    Copy the frames of an input depth recording into an output file, batch by batch,
    check that the output reads back identical to the input, and optionally delete the
    input.

    Args:
    input_file (str): Path to depth file to read frames from
    output_file (str): Path to output file
    frame_batches (list): Frame index batches to copy, in order
    fps (int): frame rate.
    delete (bool): Delete the original depth file if True.
    threads (int): Number of threads used to encode video.
    mapping (str or int): Indicate which video stream to from the inputted file
    avi_encode (bool): Encode the frames as video if True, else append them as raw
        uint16 bytes

    Returns:
    """

    video_pipe = None

    for batch in iterate(frame_batches, "Encoding batches"):
        frames = load_movie_data(input_file, batch, mapping=mapping)
        if avi_encode:
            video_pipe = write_frames(
                output_file,
                frames,
                pipe=video_pipe,
                close_pipe=False,
                threads=threads,
                fps=fps,
            )
        else:
            with open(output_file, "ab") as f:
                f.write(frames.astype("uint16").tobytes())

    if video_pipe:
        video_pipe.communicate()

    for batch in iterate(frame_batches, "Checking data integrity"):
        raw_frames = load_movie_data(input_file, batch, mapping=mapping)
        encoded_frames = load_movie_data(output_file, batch, mapping=mapping)

        if not np.array_equal(raw_frames, encoded_frames):
            raise RuntimeError(
                f"Raw frames and encoded frames not equal from {batch[0]} to {batch[-1]}"
            )

    current().status("Encoding successful")

    if delete:
        current().status(f"Deleting {input_file}")
        os.remove(input_file)


def convert_raw_to_avi_wrapper(
    input_file, output_file, chunk_size, fps, delete, threads, mapping
):
    """
    compress a raw depth file into an avi file (with depth values) that is 8x smaller.

    Args:
    input_file (str): Path to depth file to convert
    output_file (str): Path to output avi file
    chunk_size (int): Size of frame chunks to iteratively process
    fps (int): frame rate.
    delete (bool): Delete the original depth file if True.
    threads (int): Number of threads used to encode video.
    mapping (str or int): Indicate which video stream to from the inputted file

    Returns:
    """

    if output_file is None:
        base_filename = splitext(basename(input_file))[0]
        output_file = join(dirname(input_file), f"{base_filename}.avi")

    vid_info = get_movie_info(input_file, mapping=mapping)
    frame_batches = gen_batch_sequence(vid_info["nframes"], chunk_size, 0)

    _copy_frames(input_file, output_file, frame_batches, fps, delete, threads, mapping)


def copy_slice_wrapper(
    input_file, output_file, copy_slice, chunk_size, fps, delete, threads, mapping, replace_existing=None
):
    """
    Copy a segment of an input depth recording into a new video file.

    When ``output_file`` already exists, ``replace_existing`` decides: True replaces it, False keeps it and
    copies nothing, None raises ``moseq2_common.project.OverwriteNeeded`` before anything is read.

    Args:
    input_file (str): Path to depth file to read segment from
    output_file (str): Path to outputted video file with copied slice.
    copy_slice (2-tuple): Frame range to copy from input file.
    chunk_size (int): Size of frame chunks to iteratively process
    fps (int): Frames per second.
    delete (bool): Delete the original depth file if True.
    threads (int): Number of threads used to encode video.
    mapping (str or int): Indicate which video stream to from the inputted file
    replace_existing (bool or None): whether to replace an ``output_file`` that already exists.

    Returns:
    """

    if output_file is None:
        base_filename = splitext(basename(input_file))[0]
        avi_encode = True
        output_file = join(dirname(input_file), f"{base_filename}.avi")
    else:
        output_filename, ext = splitext(basename(output_file))
        if ext == ".avi":
            avi_encode = True
        else:
            avi_encode = False

    if exists(output_file) and not replace_existing:
        if replace_existing is None:
            raise OverwriteNeeded(output_file, step="copy_slice_wrapper", option="replace_existing")
        return

    vid_info = get_movie_info(input_file)
    copy_slice = (copy_slice[0], np.minimum(copy_slice[1], vid_info["nframes"]))
    nframes = copy_slice[1] - copy_slice[0]
    offset = copy_slice[0]

    frame_batches = gen_batch_sequence(nframes, chunk_size, 0, offset)

    _copy_frames(
        input_file,
        output_file,
        frame_batches,
        fps,
        delete,
        threads,
        mapping,
        avi_encode=avi_encode,
    )
