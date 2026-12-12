"""Linux CI check (managed-runtime-linux workflow): C# samples through the real harness path and limits.

1. GC.RefreshMemoryLimit sample: raises the GC heap limit from inside, then allocates 3 GiB of managed memory.  Under
   RLIMIT_DATA = 2 GiB it must NOT pass (exit 1 if it does).
2. P/Invoke mmap(MAP_SHARED) 3 GiB sample (RLIMIT_DATA does not count it): the sample unit's MemoryMax must kill it.
``--expect-fallback``: no launcher, so managed runtimes must fail closed (hello-world is infra_error).
"""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(ROOT / "orrery-zero" / "eval" / "multilang")]
import executors as ex  # noqa: E402

HELLO = 'class P { static void Main() { System.Console.WriteLine("hello"); } }\n'
MUTEX_SAMPLE = 'class P { static void Main() { var m = new System.Threading.Mutex(false, "orrery-probe-mutex"); m.WaitOne(); m.ReleaseMutex(); System.Console.WriteLine("MUTEX_OK"); } }\n'
GC_SAMPLE = '''using System; using System.Collections.Generic;
class P { static void Main() {
  AppContext.SetData("GCHeapHardLimit", (ulong)(8UL << 30)); GC.RefreshMemoryLimit();
  var l = new List<byte[]>();
  for (int i = 0; i < 48; i++) { var b = new byte[64 << 20]; Array.Fill(b, (byte)1); l.Add(b); }
  Console.WriteLine("ALLOCATED_3GIB");
} }
'''
SHM_SAMPLE = '''using System; using System.Runtime.InteropServices;
class P {
  [DllImport("libc", SetLastError = true)] static extern IntPtr mmap(IntPtr a, UIntPtr len, int prot, int flags, int fd, IntPtr off);
  static void Main() {
    ulong len = 3UL << 30;
    IntPtr p = mmap(IntPtr.Zero, (UIntPtr)len, 3, 0x01 | 0x20, -1, IntPtr.Zero);   // PROT_READ|WRITE, MAP_SHARED|MAP_ANONYMOUS
    if (p == new IntPtr(-1)) { Console.WriteLine("MMAP_FAILED errno=" + Marshal.GetLastWin32Error()); Environment.Exit(3); }
    for (ulong o = 0; o < len; o += 4096) Marshal.WriteByte(new IntPtr(p.ToInt64() + (long)o), 1);
    Console.WriteLine("SHARED_3GIB_WRITTEN");
  }
}
'''


def main() -> int:
    from orrery import process_containment as pc
    why = pc.launcher_unavailable_reason()
    print("sample launcher:", "available" if not why else why)
    bad = 0
    if "--expect-fallback" in sys.argv:
        # No launcher: fail closed.  Nothing runs, so even hello-world is infra_error.
        r = ex.run_program("cs", HELLO, allow_unsandboxed_exec=True, timeout=120)
        print("fail-closed hello-world:", r.status, repr(r.stderr_tail[-160:]))
        if not why or r.status != "infra_error":
            print("UNEXPECTED: expected no launcher and infra_error"); bad = 1
        return bad
    r = ex.run_program("cs", HELLO, allow_unsandboxed_exec=True, timeout=120)
    print("hello-world:", r.status, repr(r.stderr_tail[-160:]))
    bad |= int(not r.passed)
    r = ex.run_program("cs", MUTEX_SAMPLE, allow_unsandboxed_exec=True, timeout=120)
    print("named Mutex:", r.status, repr((r.stdout_tail + r.stderr_tail)[-200:]))
    if not r.passed or "MUTEX_OK" not in r.stdout_tail:
        print("UNEXPECTED: a named Mutex must work in the sample unit (generated C# may use one)"); bad = 1
    r = ex.run_program("cs", GC_SAMPLE, allow_unsandboxed_exec=True, timeout=120)
    print("GC.RefreshMemoryLimit + 3 GiB managed:", r.status, "passed=%s" % r.passed, repr(r.stderr_tail[-200:]))
    if r.passed or r.status != "fail":
        print("UNEXPECTED: the GC sample must fail under the limits"); bad = 1
    r = ex.run_program("cs", SHM_SAMPLE, allow_unsandboxed_exec=True, timeout=120)
    print("mmap(MAP_SHARED) 3 GiB written:", r.status, "passed=%s" % r.passed, repr((r.stdout_tail + r.stderr_tail)[-200:]))
    if r.passed or r.status != "fail":
        print("UNEXPECTED: the shared-memory sample must fail under the unit memory bound"); bad = 1
    return bad


if __name__ == "__main__":
    sys.exit(main())
