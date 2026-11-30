typedef int (*fp)(int);
__attribute__((noinline)) int callit(fp f, int x) { return f(x) + 1; }
