# Reference-supported decisions and packet capacity

Run `python semantic_support/verify.py` from the supplement directory with Python 3 and NumPy. The program reads the two CSV files alongside it and checks the calculated estimates against `estimates.json`. It can also be invoked by its absolute path from another directory.

Each row of `fixed_worlds.csv` represents one of 512 balanced connectivity worlds. The columns named `supported` indicate a correct decision that remains certified after all retained reference-wrong facts are removed, under horizontal pairing and geometric priority with packet capacity 40. Columns named `correct_b64` indicate an ordinary correct decision at capacity 64. CLM, original linear and optimized logistic share the encoder and all 512 worlds.

Each row of `paired_training.csv` represents a training seed and one of the same worlds. The columns indicate reference-supported correct decisions for the CLM and original linear fits at capacity 40. There are ten paired training seeds. These rows reuse the 512 worlds.

The endpoint differences and intervals are descriptive. The fixed-checkpoint comparisons bootstrap paired worlds within the two equally sized reference-connectivity classes. The seed interval resamples ten paired seed IDs with all worlds fixed. The crossed interval independently resamples ten paired seed IDs and the worlds within each reference class. There are 20,000 replicates per interval. The generator seeds are in `resampling.json`. All interval endpoints are the 2.5th and 97.5th percentiles, using NumPy's default linear quantile convention. Full-precision values in the JSON are percentage points.
