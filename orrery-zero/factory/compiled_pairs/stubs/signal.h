#ifndef _STUB_SIGNAL_H
#define _STUB_SIGNAL_H
typedef int sig_atomic_t; typedef void (*sighandler_t)(int);
#define SIGINT 2
#define SIGTERM 15
sighandler_t signal(int, sighandler_t); int raise(int);
#endif
