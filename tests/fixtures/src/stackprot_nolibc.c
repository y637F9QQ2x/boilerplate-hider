typedef __SIZE_TYPE__ size_t;
char *strcpy(char *, const char *);
size_t strlen(const char *);
int puts(const char *);
void *memset(void *, int, size_t);
__attribute__((noinline)) int value_ret(const char *s) { char buf[64]; strcpy(buf, s); return (int)strlen(buf) + buf[3]; }
__attribute__((noinline)) void void_fn(const char *s) { char buf[64]; strcpy(buf, s); puts(buf); }
__attribute__((noinline)) int big(const char *s, int n) { char buf[0x3000]; memset(buf, n, sizeof buf); strcpy(buf, s); return buf[n]; }
