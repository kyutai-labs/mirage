# Data

The two synthetic data pipelines of the MIRAGE paper:

- [MIRAPIX](mirapix/README.md) turns image-text datasets into synthetic image streams with dialogues. It needs no video.
- [MIRAVID](miravid/README.md) annotates real videos with a VLM into narrations and whole-video dialogues.

The training code reads both through `mirage/train/sources/`, from the folder `$MIRAGE_DATA`. Each README gives the sources, the build commands, the output format and the statistics of the data.
