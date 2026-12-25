# Data (not included)
Download the SCANIA Component X dataset from the Swedish National Data Service
(https://snd.se/en/catalogue/dataset/2024-34) and place here:

- `train_tte.csv`
- `train_specifications.csv`
- `train_operational_readouts_sample.csv.gz`: a balanced subsample (e.g. 750 vehicles with a repair and 750 without) of the dataset's training operational readouts, saved as gzip CSV.

Then set `DATA_DIR = "../data/"` in the Part 7 configuration cell of the notebook.
Check the dataset license on the SND page before redistributing any file.
