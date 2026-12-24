"""Only for Windows fixture subprocesses. Linux uses its native flock."""
import msvcrt
LOCK_EX, LOCK_NB = 2, 4
def flock(file, flags):
    file.seek(0)
    mode = msvcrt.LK_NBLCK if flags & LOCK_NB else msvcrt.LK_LOCK
    msvcrt.locking(file.fileno(), mode, 1)
