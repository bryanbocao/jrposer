# Activity annotations

`activity_intervals.csv` contains the authors' curated frame-level annotations:
510 intervals and 34 activity definitions. No motion data is included.

Each row identifies a dataset, subject, recording, activity ID/name and frame
range at 25 fps. Positive end indices are exclusive; `-1` includes the recording's
final frame. Subjects 01-08 are training and 09-10 are testing.

The default `experiment` profile selects the class coverage documented in the
repository README; `all-annotated` selects every row. Local preparation includes
both separately annotated Clapping recordings and repairs final-frame handling,
so generated data is not a bitwise copy of historical experiment exports.

Use trusted originals from the dataset providers. The annotations do not grant
permission to redistribute source or processed motion data, and no motion-data
redistribution permission has been obtained. Keep any generated tensors local
unless you obtain the required rights.
