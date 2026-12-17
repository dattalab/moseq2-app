"""The folder dask makes in a PCA step's cache folder (``_pca`` unless ``dask_cache_path`` says otherwise) to spill
into: deleted once the step's cluster has closed and it holds nothing but dask's empty lock files."""


def _scratch(folder, *, worker=False):
    from moseq2_pca.util import SCRATCH_FOLDER

    scratch = folder / SCRATCH_FOLDER
    scratch.mkdir()
    (scratch / "global.lock").touch()
    (scratch / "purge.lock").touch()
    if worker:
        (scratch / "worker-1a2b3c").mkdir()
    return scratch


def test_the_scratch_folder_holding_only_empty_locks_is_deleted(tmp_path):
    from moseq2_pca.util import remove_empty_scratch

    scratch = _scratch(tmp_path)
    remove_empty_scratch(tmp_path)

    assert not scratch.exists()
    assert tmp_path.is_dir()


def test_a_scratch_folder_another_cluster_still_uses_is_kept(tmp_path):
    from moseq2_pca.util import remove_empty_scratch

    scratch = _scratch(tmp_path, worker=True)
    remove_empty_scratch(tmp_path)

    assert sorted(p.name for p in scratch.iterdir()) == ["global.lock", "purge.lock", "worker-1a2b3c"]


def test_a_cache_folder_without_one_is_left_as_it_is(tmp_path):
    from moseq2_pca.util import remove_empty_scratch

    remove_empty_scratch(tmp_path / "missing")
    remove_empty_scratch(tmp_path)

    assert list(tmp_path.iterdir()) == []
