"""What a fit, or labelling, says at each stage before its first round (or recording) ends (Claude's drafts).

They are status lines of the run (``moseq2_common.report``), and Fit model's window shows the one said last until
the first round ends (``moseq2_model.project.fit_running_text``). This module imports nothing heavy, so the window
can read them without importing jax.
"""

#: Before the run's process says anything.
STARTING = "Starting the fit…"
#: While a fit reads the PC scores.
LOADING_SCORES = "Loading the PC scores…"
#: While a fit whitens the scores and builds the model.
SETTING_UP = "Setting up the model…"
#: Before a fit's first round, which takes longer while jax compiles the sampler.
COMPILING = "Compiling the model for its first round; later rounds are faster…"
#: When a fit continues from its save (``moseq2_model.train.saves``).
CONTINUING = "Continuing the fit from round {round} of {total}, from its last save."
#: While labelling reads the model and the scores, and before its first recording.
LOADING_MODEL = "Loading the model and the PC scores…"
COMPILING_LABELS = "Compiling the model for the first recording; later recordings are faster…"

#: The lines, as said (``CONTINUING`` by its start).
LINES = (LOADING_SCORES, SETTING_UP, COMPILING, LOADING_MODEL, COMPILING_LABELS)


def continuing(text) -> bool:
    """Whether ``text`` is a fit's ``CONTINUING`` line."""
    return isinstance(text, str) and text.startswith(CONTINUING.split("{", 1)[0])


def starting_line(text) -> str | None:
    """``text`` when it is one of the lines above, else None."""
    if not isinstance(text, str):
        return None
    return text if text in LINES or continuing(text) else None
