# Bundled AVSS demo data

Four two-speaker mixtures made from **Audio-Visual Lombard Grid Speech Corpus**
recordings by Najwa Alghamdi, Steve Maddock, Ricard Marxer, Jon Barker and
Guy J. Brown. The source recordings and these adaptations are available under
[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).
See the [corpus download page](https://spandh.dcs.shef.ac.uk/avlombard/) and
[paper](https://doi.org/10.1121/1.5042758).

Each row pairs two plain-speech utterances from the source audio and front-video
archives for talkers 16 and 22.

| Reference s1 | Reference s2 |
| --- | --- |
| `s16_p_bbam1a` | `s22_p_bbbg4a` |
| `s16_p_bbba2p` | `s22_p_bbwo6s` |
| `s16_p_bbbb4p` | `s22_p_bbwt7p` |
| `s16_p_bbiszs` | `s22_p_bgai7p` |

The references preserve the original 16 kHz mono sampling rate. The two
utterances in each pair have equal RMS before padding. Shorter audio is
zero-padded, and a shared gain is applied before summing the references into
the mixture. The front videos were converted to 25 fps and cropped around each
talker's mouth, then resized to 88 × 88 grayscale. The crops follow the audio
timeline, with the final frame repeated when padding is needed. Only the
cropped frames are included in this directory.

Within each clip ID, hyphens replace the source filename underscores. The
underscore in each WAV basename separates the two clip IDs. The same WAV
basename is used under `audio/mix`, `audio/s1`, and `audio/s2`. The two
corresponding `mouths/*.npz` files store uint8 frames in the `data` array.

These examples are for the notebook demo. They were not used for model training
or to compute the reported course validation results.
