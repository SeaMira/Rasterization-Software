"""Takes a file out of the Windows cache, so that the next run reads it from the disk:  sin_cache.py <file> [check]

Opening a file without buffering makes Windows drop its cached pages. Nobody else can have it open.
With "check", 2000 random reads of 10 KB say how long one takes now."""
import ctypes, os, random, sys, time
from ctypes import wintypes as w
k = ctypes.WinDLL("kernel32", use_last_error=True)
k.CreateFileW.restype = w.HANDLE
k.CreateFileW.argtypes = [w.LPCWSTR, w.DWORD, w.DWORD, w.LPVOID, w.DWORD, w.DWORD, w.HANDLE]
h = k.CreateFileW(sys.argv[1], 0x80000000, 0, None, 3, 0x20000000, None)  # GENERIC_READ, alone, NO_BUFFERING
if h in (None, w.HANDLE(-1).value): sys.exit(f"cannot open it alone: error {ctypes.get_last_error()}")
k.CloseHandle(w.HANDLE(h))
if len(sys.argv) > 2:
    size = os.path.getsize(sys.argv[1])
    for name in ("first time", "again"):
        rng = random.Random(1)
        with open(sys.argv[1], "rb", buffering=0) as f:
            t = time.perf_counter()
            for _ in range(2000): f.seek(rng.randrange(size - 11000)); f.read(10780)
            print(f"{name}: {(time.perf_counter() - t) / 2000 * 1e6:.0f} us per read")
