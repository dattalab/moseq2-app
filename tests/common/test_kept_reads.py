"""What a read of a project's state takes from a file is kept while the file is unchanged.

``moseq2_common.reading.kept`` keeps the records outputs carry, the ``.h5`` attributes and the inputs'
fingerprints for as long as each file's inode, size and times are the same, so judging a project a second time
opens no HDF5 file; records are parsed on libyaml's C parser (``moseq2_common.yaml.read_record_yaml``), which reads
them as ``ruamel``'s safe loader does.
"""

from __future__ import annotations

import io
import os
import time

import h5py
import pytest

from moseq2_common.records import read_record, write_record, write_sidecar
from moseq2_common.yaml import read_record_yaml, read_yaml

SCALARS = """\
a: yes
b: 06:00:00
c: 1e6
d: 1.0e+6
e: on
f: 0o17
g: 017
h: .inf
i: ~
j: 2026-12-18
k: 2026-12-18T10:00:00-05:00
l: 0x1F
m: -12
n: +3.5
o: NO
p: True
q: null
r: ''
s: 1_000
t: .5
u: -.inf
v: 12:30
w: [1, two, 3.0, false]
x: !!omap [{one: 1}, {two: 2}]
y: "quoted: yes"
z: 0
"""


def test_records_parse_as_ruamel_reads_them():
    assert read_record_yaml(SCALARS) == read_yaml(io.StringIO(SCALARS))


def _h5(path):
    with h5py.File(path, "w") as f:
        f.create_dataset("x", data=[1, 2, 3])
    write_record(path, {"step": "test", "options": {"value": 1}})
    return path


def test_a_record_read_again_opens_no_file_until_it_changes(tmp_path, monkeypatch):
    path = _h5(tmp_path / "out.h5")
    assert read_record(path)["options"] == {"value": 1}
    opens = []
    real = h5py.File.__init__

    def counting(self, name, *args, **kwargs):
        opens.append(name)
        return real(self, name, *args, **kwargs)

    monkeypatch.setattr(h5py.File, "__init__", counting)
    first = read_record(path)
    first["options"]["value"] = 99  # each caller gets its own copy
    assert read_record(path)["options"] == {"value": 1}
    assert opens == []

    time.sleep(0.01)
    with h5py.File(path, "a") as f:
        f.attrs["provenance"] = "step: test\noptions:\n  value: 2\n"
    assert read_record(path)["options"] == {"value": 2}
    assert opens


def test_a_sidecar_record_is_read_again_once_rewritten(tmp_path):
    output = tmp_path / "model.p"
    output.write_bytes(b"model")
    write_sidecar(output, {"step": "fit-model", "options": {"kappa": 1}})
    assert read_record(output)["options"] == {"kappa": 1}
    write_sidecar(output, {"step": "fit-model", "options": {"kappa": 20}})
    assert read_record(output)["options"] == {"kappa": 20}


def test_judging_a_project_again_opens_no_hdf5_file(tmp_path, monkeypatch):
    from model_projects import model_project

    from moseq2_common.up_to_date import earlier_out_of_date

    project = model_project(tmp_path / "project")
    first = earlier_out_of_date(project, "fit-model")
    opens = []
    real = h5py.File.__init__

    def counting(self, name, *args, **kwargs):
        opens.append(name)
        return real(self, name, *args, **kwargs)

    monkeypatch.setattr(h5py.File, "__init__", counting)
    assert earlier_out_of_date(project, "fit-model") == first
    assert opens == []
