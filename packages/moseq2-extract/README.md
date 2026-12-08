# MoSeq2-Extract: Depth Video Rodent-Tracking Toolkit
 
[![Build Status](https://travis-ci.com/dattalab/moseq2-extract.svg?token=gvoikVySDHEmvHT7Dbed&branch=test-suite)](https://travis-ci.com/dattalab/moseq2-extract)
[![codecov](https://codecov.io/gh/dattalab/moseq2-extract/branch/test-suite/graph/badge.svg?token=ICPjpMMwYZ)](https://codecov.io/gh/dattalab/moseq2-extract)
[![DOI](https://zenodo.org/badge/120829989.svg)](https://zenodo.org/badge/latestdoi/120829989)

# Installation

`moseq2-extract` is one package of the MoSeq2 pipeline. Install the whole pipeline:

```bash
python -m pip install moseq2-app
```

You need Python 3.10 or newer on your system. [The installation
guide](https://github.com/dattalab/moseq2-app/wiki/MoSeq2-Installation) carries
the whole procedure, including the notebooks.

To install this package on its own: `python -m pip install moseq2-extract`.

# [Documentation: MoSeq2 Wiki](https://github.com/dattalab/moseq2-app/wiki)
You can find more information about MoSeq Pipeline, installation, step-by-step instructions, documentation for Command Line Interface(CLI), tutorials etc in [MoSeq2 Wiki](https://github.com/dattalab/moseq2-app/wiki).

# Command line
`moseq2-app` installs the `moseq2` command, which runs extraction:

- In your project folder, `moseq2 find-roi` finds a recording's arena and background, and `moseq2 extract` extracts the recordings that need it, as the pipeline notebook's Arena tool and Extract steps do.
- On files you name, `moseq2 standalone find-roi` and `moseq2 standalone extract` work on each recording named, `moseq2 standalone generate-config` writes a settings file, `moseq2 standalone download-flip-classifier` downloads the published head/tail classifier, `moseq2 standalone convert-raw-to-avi` compresses a raw `.dat` recording into an `.avi`, and `moseq2 standalone copy-slice` copies a range of frames into a new video file.

Run `moseq2 --version` to check the version, and `moseq2 --help` (or `moseq2 <command> --help`) to see every command and its options.


# Community Support and Contributing
- Please join [![MoSeq Slack Channel](https://img.shields.io/badge/slack-MoSeq-blue.svg?logo=slack)](https://moseqworkspace.slack.com) to post questions and interactive with MoSeq developers and users.
- If you encounter bugs, errors or issues, please submit a Bug report [here](https://github.com/dattalab/moseq2-app/issues/new/choose). We encourage you to check out the [troubleshooting and tips section](https://github.com/dattalab/moseq2-app/wiki/Troubleshooting-and-Tips) and search your issues in [the existing issues](https://github.com/dattalab/moseq2-app/issues) first.   
- If you want to see certain features in MoSeq or you have new ideas, please submit a Feature request [here](https://github.com/dattalab/moseq2-app/issues/new/choose).
- If you want to contribute to our codebases, please check out our [Developer Guidelines](https://github.com/dattalab/moseq2-app/wiki/MoSeq-Developer-Guidelines).
- Please tell us what you think by filling out [this user survey](https://forms.gle/FbtEN8E382y8jF3p6).

# License

MoSeq is freely available for academic use under a license provided by Harvard University. Please refer to the license file for details. If you are interested in using MoSeq for commercial purposes please contact Bob Datta directly at srdatta@hms.harvard.edu, who will put you in touch with the appropriate people in the Harvard Technology Transfer office.
