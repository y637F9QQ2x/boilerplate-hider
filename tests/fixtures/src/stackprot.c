#include <stdio.h>
#include <string.h>
#include <stdlib.h>
__attribute__((noinline)) int value_ret(const char *s) { char buf[64]; strcpy(buf, s); return (int)strlen(buf) + buf[3]; }
__attribute__((noinline)) void void_fn(const char *s) { char buf[64]; strcpy(buf, s); puts(buf); }
__attribute__((noinline)) int loop_fn(int n, const char *s) { char buf[32]; int t = 0; for (int i = 0; i < n; i++) { snprintf(buf, sizeof buf, "%d%s", i, s); t += buf[1]; } return t; }
__attribute__((noinline)) long big_frame(int n) { char *p = alloca(n); memset(p, 1, n); return p[n/2]; }
int main(int argc, char **argv) { return value_ret(argv[0]) + loop_fn(argc, argv[0]) + (int)big_frame(argc*100) + (void_fn(argv[0]), 0); }
