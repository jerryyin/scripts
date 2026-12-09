// LD_PRELOAD shim: redirect RCCL's /dev/shm/nccl-* segments to the directory in NCCL_SHM_REDIRECT_DIR.
// For a container whose /dev/shm is a 64 MB tmpfs (each RCCL rank maps a 41 MB segment: two ranks do not fit).
// Only paths starting with /dev/shm/nccl- are touched; the template/path buffers handed back keep their /dev/shm name,
// so every process that preloads this shim maps the same name to the same file.
#define _GNU_SOURCE
#include <dlfcn.h>
#include <fcntl.h>
#include <stdarg.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <unistd.h>
#include <limits.h>

#define PFX "/dev/shm/nccl-"
static const char *redirect(const char *path, char *out, size_t n) {
  const char *dir = getenv("NCCL_SHM_REDIRECT_DIR");
  if (!dir || !path || strncmp(path, PFX, sizeof(PFX) - 1) != 0) return path;
  snprintf(out, n, "%s/%s", dir, path + sizeof("/dev/shm/") - 1);
  return out;
}
#define REAL(name) static __typeof__(&name) real; if (!real) real = dlsym(RTLD_NEXT, #name)

int open(const char *path, int flags, ...) {
  REAL(open); char b[PATH_MAX]; mode_t mode = 0;
  if (flags & (O_CREAT | O_TMPFILE)) { va_list ap; va_start(ap, flags); mode = va_arg(ap, mode_t); va_end(ap); }
  return real(redirect(path, b, sizeof b), flags, mode);
}
int open64(const char *path, int flags, ...) {
  REAL(open64); char b[PATH_MAX]; mode_t mode = 0;
  if (flags & (O_CREAT | O_TMPFILE)) { va_list ap; va_start(ap, flags); mode = va_arg(ap, mode_t); va_end(ap); }
  return real(redirect(path, b, sizeof b), flags, mode);
}
int unlink(const char *path) { REAL(unlink); char b[PATH_MAX]; return real(redirect(path, b, sizeof b)); }
int access(const char *path, int m) { REAL(access); char b[PATH_MAX]; return real(redirect(path, b, sizeof b), m); }
int mkstemp(char *tmpl) {
  REAL(mkstemp); char b[PATH_MAX];
  const char *r = redirect(tmpl, b, sizeof b);
  if (r == tmpl) return real(tmpl);
  int fd = real(b);  // b was rewritten in place with the random suffix
  if (fd >= 0) memcpy(tmpl + strlen(tmpl) - 6, b + strlen(b) - 6, 6);
  return fd;
}
