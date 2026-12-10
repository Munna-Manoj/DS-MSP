---
description: Set up the DS-MSP source examples and optional datasets so you can run the programs used in the geometry book.
---

# Get the book's example files

Some lessons use small files bundled with the DS-MSP source repository. This page prepares those examples. You do not need a source checkout to calibrate in Studio or run the [first Python example](first-steps.md).

## Set up the source examples { #setup-once }

You need Python 3.10 or later, the active environment from [Install DS-MSP](install.md), and Git. If Git is not installed, use the [Git installation instructions](https://git-scm.com/book/en/v2/Getting-Started-Installing-Git) before running the clone command.

```console
$ git clone https://github.com/Munna-Manoj/DS-MSP.git
$ cd DS-MSP
$ python -m pip install -e ".[calib]"
```

The `DS-MSP` folder is the **repository root**. Run the book's `python -m docs_src...` commands from this folder, using the same active environment. An ordinary package installation does not include the `docs_src` example directory.

## Download data only when a lesson needs it

The early examples use synthetic points or bundled files. When a lesson specifically asks for TUM-VI, download it from the repository root:

```bash
bash scripts/download_datasets.sh tumvi
```

This command needs Bash. On Windows, use Git Bash or WSL for the download step. Read the [dataset guide](https://github.com/Munna-Manoj/DS-MSP/blob/main/datasets/README.md) for download details and disk requirements before starting it.

TUM-VI supplies recorded camera data for the lessons that compare their results with a published calibration. Downloading it is optional for other workflows, including calibration with your own photos.

## Return to your lesson

Follow [the book's reading sequence](book.md) when you want to learn the concepts. If your goal is to calibrate your own camera now, use [the calibration guide](../how-to/README.md). For software integration, use [Build with Python](../reference/index.md).
