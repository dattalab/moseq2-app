# MoSeq2-model 

[![codecov](https://codecov.io/gh/dattalab/moseq2_model/branch/master/graph/badge.svg?token=q9xxVhps5o)](https://codecov.io/gh/dattalab/moseq2_model)
[![DOI](https://zenodo.org/badge/81390468.svg)](https://zenodo.org/badge/latestdoi/81390468)

# Installation

`moseq2-model` is one package of the MoSeq2 pipeline. Install the whole pipeline:

```bash
python -m pip install moseq2-app
```

You need Python 3.10 or newer on your system. [The installation
guide](https://github.com/dattalab/moseq2-app/wiki/MoSeq2-Installation) carries
the whole procedure, including the notebooks.

To install this package on its own: `python -m pip install moseq2-model`.

# [Documentation: MoSeq2 Wiki](https://github.com/dattalab/moseq2-app/wiki)
You can find more information about MoSeq Pipeline, installation, step-by-step instructions, documentation for Command Line Interface(CLI), tutorials etc in [MoSeq2 Wiki](https://github.com/dattalab/moseq2-app/wiki).

# Command line
`moseq2-app` installs the `moseq2` command, which fits the model and labels recordings with it:

- `moseq2 fit-model`, run in your project folder, fits the model that splits the animal's behavior into syllables, as the pipeline notebook's Fit model step does.
- `moseq2 apply-model`, run in your project folder, labels recordings added to the project after the model was fitted with that model, as the Apply model window does (`from moseq2_app.notebook import apply_model`, then `apply_model()`, in a cell of its own).
- `moseq2 standalone fit-model` fits a model to the PC scores in a scores file, `moseq2 standalone apply-model` labels the recordings in a scores file with a model fitted before, and `moseq2 standalone count-frames` counts the frames with scores in a scores file.

Run `moseq2 --version` to check the version, and `moseq2 --help` (or `moseq2 <command> --help`) to see every command and its options.

# Community Support and Contributing
- Please join [![MoSeq Slack Channel](https://img.shields.io/badge/slack-MoSeq-blue.svg?logo=slack)](https://moseqworkspace.slack.com) to post questions and interactive with MoSeq developers and users.
- If you encounter bugs, errors or issues, please submit a Bug report [here](https://github.com/dattalab/moseq2-app/issues/new/choose). We encourage you to check out the [troubleshooting and tips section](https://github.com/dattalab/moseq2-app/wiki/Troubleshooting-and-Tips) and search your issues in [the existing issues](https://github.com/dattalab/moseq2-app/issues) first.   
- If you want to see certain features in MoSeq or you have new ideas, please submit a Feature request [here](https://github.com/dattalab/moseq2-app/issues/new/choose).
- If you want to contribute to our codebases, please check out our [Developer Guidelines](https://github.com/dattalab/moseq2-app/wiki/MoSeq-Developer-Guidelines).
- Please tell us what you think by filling out [this user survey](https://forms.gle/FbtEN8E382y8jF3p6).

# License
MoSeq is freely available for academic use under a license provided by Harvard University. Please refer to the license file for details. If you are interested in using MoSeq for commercial purposes please contact Bob Datta directly at srdatta@hms.harvard.edu, who will put you in touch with the appropriate people in the Harvard Technology Transfer office.
