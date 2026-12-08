"""
What the 1.5 notebooks' first cells import from here, so that a 1.5 notebook stops at its first cell with a
message to download the current notebooks (``moseq2_common.project.outdated_names``).
"""

from moseq2_common.project import outdated_names

__getattr__ = outdated_names(__name__, ("restore_progress_vars", "check_progress", "update_progress",
                                        "progress_path_sanity_check"))
