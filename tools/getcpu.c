/* A sched_getcpu() that remembers its answer, for gpu_cloud.py to preload.
 *
 * The allocator in Mojo's runtime calls it for every allocation. That takes
 * a nanosecond on Linux, but is a system call of 1.2 microseconds in gVisor,
 * where Modal runs containers: it was 96% of what the host did in a training
 * step. The answer may always be out of date, as a thread can move right
 * after the call, so callers must bear an old one. */
#define _GNU_SOURCE
#include <sys/syscall.h>
#include <unistd.h>

int sched_getcpu(void) {
    static __thread int cpu;
    static __thread unsigned calls;
    if (calls++ % 4096 == 0) {
        unsigned now = 0;
        cpu = syscall(SYS_getcpu, &now, 0, 0) == 0 ? (int)now : 0;
    }
    return cpu;
}
