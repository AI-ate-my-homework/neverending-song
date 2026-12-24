# Engine results on real voices

## Data (all CC BY 4.0; not stored in this repo)
- **vocadito**: Bittner, Pasalo, Bosch, Meseguer Brocal, Rubinstein. doi:10.5281/zenodo.5578807.
  Solo singing, 40 tracks, 29 singers. md5 checked.
- **AVP-LVT Vocal Percussion**: Delgado Luezas. doi:10.5281/zenodo.5578744. We use the
  "Personal" improvisations of 28 beatboxers. md5 checked.
- **FLEURS**: Conneau et al., arXiv:2205.12446, huggingface.co/datasets/google/fleurs. The first
  20 files each of English and Hindi, from its dev and test archives (partial download, so
  no checksum).

## Method
Clips are up to 5.5 s, starting just before a note or hit. Each goes through a simulated phone
line at four settings: good, noisy (-32 dB noise, 1% loss), gated (noise gate, 2% loss) and
bad (-27 dB noise, 5% loss). Odd and even singer or beatboxer numbers form separate splits.
Speech uses FLEURS' own dev/test archives; speaker overlap there was not checked. All tuning
used `dev`. The held-out split was run once per engine, after the engine was frozen.

    python bench/real_voices.py <data folder> --split test --shard 0/3 --out a.json   # then 1/3, 2/3
    python bench/real_voices.py --report a.json b.json c.json

## Held-out numbers (all four lines pooled: 216 sung, 112 beatbox, 160 speech runs)
| | before | after |
|---|---|---|
| Singing recognised | 85% | 95% |
| Singing recognised, bad line | 61% | 93% |
| Notes found, right within 1 semitone (missed clips count as 0) | 66% | 79% |
| Same, bad line | 39% | 72% |
| Same, only clips recognised as sung (second human annotator: 84%) | 78% | 83% |
| Detected notes that match an annotated one | 65% | 79% |
| Notes an octave off | 4.1% | 1.6% |
| Pitch frames within half a semitone | 81% | 92% |
| Sung note onset error, median | 14 ms | 14 ms |
| Output tuning error, median (separate autocorrelation check) | 0.03 st | 0.02 st |
| Detected notes kept in the song | 73% | 90% |
| Beatbox recognised as rhythm | 93% | **91%, worse** |
| Beatbox hits found within 70 ms (missed clips count as 0) | 54% | 72% |
| Speech treated as rhythm | 95% | **86%, worse** |
| Longest hole in any mix | 1.02 s | 0.20 s |
| Lowest voice over band | 1.7 dB | 2.9 dB |
| Highest peak | 0.90 | 0.90 |
| Crashes / real clips called silent | 0 / 2 | 0 / 0 |
| Time per clip, mean by type / worst (3 at once) | 0.7-0.9 / 3.1 s | 0.7-0.9 / 3.1 s |

`make()` has no separate "speech" kind: talking is meant to come back as `rhythm`.

## Known weaknesses
- About 1 in 7 talkers is treated as a singer and gets tuned. This was a deliberate trade for
  missing fewer singers. The host should not insist that the caller sang.
- About 1 in 10 beatbox clips is also called singing, and quiet hits are missed on noisy lines.
- On bad lines about a quarter of the notes are still missed or wrong.
- Phrases longer than the 4.8 s loop are cut.
- Dog barks, touch tones and music produce a safe mix; they are not rejected.
- The phone line is simulated. No real call and no listening test is included.
- The classifier weights come from 49 singing, 28 beatbox and 40 speech clips.
- The synthetic singer in `song/fake_singer.py` was corrected (pulses were rounded to whole
  samples, which adds a false lower octave), so synthetic scores are not comparable with older ones.
