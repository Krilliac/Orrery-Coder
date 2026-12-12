/* orrery-sample-exec: the only holder of CAP_SETUID / CAP_SETGID in the quality-baseline run units.
 *
 * Installed per label, root-owned, mode 0755, in a root-owned directory, with the file capabilities
 * cap_setuid,cap_setgid+ep, compiled with -DSAMPLE_UID=<uid> -DSAMPLE_GID=<gid> (that label's sample identity).  The
 * evaluator holds NO capability; its bootstrap execs this helper as the last step before the sample.
 *
 *   orrery-sample-exec -- <program> [args...]
 *
 * It accepts no uid, gid or option: the identity is compiled in, so it cannot be steered to any other (root included).
 * Steps: setgroups(0) / setresgid / setresuid to the compiled-in identity, clear the ambient set, capset all-zero,
 * PR_SET_NO_NEW_PRIVS, verify through getres[ug]id and /proc/self/status (CapInh/CapPrm/CapEff/CapAmb zero), then execvp.
 * Any failure exits 126 without running the program.  It runs nothing from a directory it was told about: the program is
 * whatever the (trusted) evaluator bootstrap passes, resolved through the unchanged PATH. */
#define _GNU_SOURCE
#include <errno.h>
#include <grp.h>
#include <linux/capability.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/prctl.h>
#include <sys/stat.h>
#include <sys/syscall.h>
#include <unistd.h>

#ifndef SAMPLE_UID
#error "compile with -DSAMPLE_UID=<uid> -DSAMPLE_GID=<gid>"
#endif
#if SAMPLE_UID == 0 || SAMPLE_GID == 0
#error "the sample identity must not be root"
#endif

static void die(const char *what) {
    fprintf(stderr, "orrery-sample-exec: %s: %s\n", what, strerror(errno));
    _exit(126);
}

int main(int argc, char **argv) {
    if (argc < 3 || strcmp(argv[1], "--") != 0) {
        fprintf(stderr, "orrery-sample-exec: usage: orrery-sample-exec -- <program> [args...] (no uid/gid/options accepted)\n");
        return 126;
    }
    if (setgroups(0, NULL) != 0) die("setgroups");
    if (setresgid(SAMPLE_GID, SAMPLE_GID, SAMPLE_GID) != 0) die("setresgid");
    if (setresuid(SAMPLE_UID, SAMPLE_UID, SAMPLE_UID) != 0) die("setresuid");
    prctl(PR_CAP_AMBIENT, PR_CAP_AMBIENT_CLEAR_ALL, 0, 0, 0);
    struct __user_cap_header_struct hdr = { _LINUX_CAPABILITY_VERSION_3, 0 };
    struct __user_cap_data_struct data[2];
    memset(data, 0, sizeof data);
    if (syscall(SYS_capset, &hdr, data) != 0) die("capset");
    if (prctl(PR_SET_NO_NEW_PRIVS, 1, 0, 0, 0) != 0) die("no_new_privs");
    uid_t r, e, s; gid_t rg, eg, sg;
    if (getresuid(&r, &e, &s) != 0 || r != SAMPLE_UID || e != SAMPLE_UID || s != SAMPLE_UID) { errno = EPERM; die("uid check"); }
    if (getresgid(&rg, &eg, &sg) != 0 || rg != SAMPLE_GID || eg != SAMPLE_GID || sg != SAMPLE_GID) { errno = EPERM; die("gid check"); }
    FILE *f = fopen("/proc/self/status", "r");
    if (!f) die("open /proc/self/status");
    char line[256];
    while (fgets(line, sizeof line, f)) {
        if (!strncmp(line, "CapInh:", 7) || !strncmp(line, "CapPrm:", 7) || !strncmp(line, "CapEff:", 7) || !strncmp(line, "CapAmb:", 7)) {
            unsigned long long v = strtoull(line + 7, NULL, 16);
            if (v != 0) { errno = EPERM; die("capabilities remain"); }
        }
    }
    fclose(f);
    umask(002);  /* group-writable results: the evaluator (same group) deletes them */
    execvp(argv[2], argv + 2);
    die("exec");
    return 126;
}
