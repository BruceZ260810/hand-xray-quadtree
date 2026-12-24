# Windows fixture adapter

[fcntl.py](fcntl.py) implements the small locking interface used by the fixture with Windows file locks. The test runner adds this directory to temporary subprocess paths only on Windows. Do not add it to the study environment. Linux and Nibi use their native file locks.
