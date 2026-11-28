Dataset cleaning notes

- Removed repeated HWiNFO header rows, malformed rows, invalid sensor values, and duplicate timestamps.
- Parsed the Date and Time columns together.
- Resampled readings into one-second bins.
- Did not interpolate missing readings.
- Kept a training example only when every second from the 10-sample input history through the 5-second-ahead target was present.
- Each row has 10 temperature features, 10 CPU-usage features, and target_temp_5s_c.
- Important: abrupt changes in the source logs are retained rather than silently smoothed away. Inspect these events before using predictions for fan control.
