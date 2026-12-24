# Model, preprocessing and Slurm

- [fetch_data.py](fetch_data.py) retrieves the authorized subset. Pin the revision first as described in [Section 2](../README.md#2-download-the-study-data).
- [data_pipeline.py](data_pipeline.py) checks patient separation, transforms boxes, creates 512 × 512 canvases and implements the three patch layouts. [cache_tokens.py](cache_tokens.py) precomputes patch samples for training.
- [train.py](train.py) defines the detector, 15 joint queries, losses and optimizer steps. [results.py](results.py) provides box scoring. Use the [formal runner](../run.py) for paired sample orders and the study timing endpoint.
- [submit.sh](submit.sh) submits one stage. [job.sh](job.sh) sets up the compute-node environment. The prepare stage uses the cluster wheelhouse. Check the installed versions in `logs/python-packages.txt`.

From the project root, submit one stage at a time. Wait for a successful Slurm exit and inspect the logs before proceeding. Default GPU requests use one H100 10 GB MIG instance. Check the allocation and available GPU type on your system. The training stage executes all 30 fits sequentially on a single GPU.
