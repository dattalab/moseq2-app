"""A SIGTERM whose ``KeyboardInterrupt`` is lost, as one is when it arrives while a garbage-collector callback runs.

Stop, ``scancel`` and a job's time limit end a step with SIGTERM, which
``moseq2_common.slurm.terminate_as_interrupt`` turns into ``KeyboardInterrupt``.
Python runs that handler wherever the main thread is, and an exception raised
inside a garbage-collector callback is printed and dropped. jax registers such a
callback, and it runs often while a fit gets ready, so a Stop sent then could be
lost. ``lose_a_sigterm`` sends this process SIGTERM from inside a callback of its
own and runs a collection, so the handler fires there, and returns the exceptions
that were dropped (``sys.unraisablehook``), so a test can check the interrupt
really was lost.
"""

from __future__ import annotations

import gc
import os
import signal
import sys


def lose_a_sigterm() -> list[type]:
    """Send this process SIGTERM inside a garbage-collector callback; the exceptions dropped there, by type."""
    lost: list[type] = []
    sent: list[bool] = []

    def dropped(info):
        lost.append(info.exc_type)

    def callback(phase, info):
        if phase == "start" and not sent:
            sent.append(True)
            os.kill(os.getpid(), signal.SIGTERM)
            for _ in range(100):  # the handler runs at one of these steps, inside the callback
                pass

    hook = sys.unraisablehook
    sys.unraisablehook = dropped
    gc.callbacks.append(callback)
    try:
        gc.collect()
    finally:
        gc.callbacks.remove(callback)
        sys.unraisablehook = hook
    return lost
