// Tiny helper for test_nccl_shm_redirect.sh; every call goes through libc so an LD_PRELOAD shim sees it.
//   shm_helper create TEMPLATE SIZE   mkstemp(TEMPLATE), posix_fallocate SIZE, mmap MAP_SHARED, write the pattern,
//                                     print the (possibly rewritten) name, then wait for a line on stdin
//   shm_helper read NAME SIZE         open(NAME, O_RDWR), fstat == SIZE, mmap MAP_SHARED, verify the pattern
//   shm_helper unlink NAME            unlink(NAME)
//   shm_helper access NAME            exit 0 if access(NAME, F_OK) == 0, else 1
//   shm_helper tiny TEMPLATE          mkstemp(TEMPLATE), write 5 bytes, close, print the name
#define _GNU_SOURCE
#include <errno.h>
#include <fcntl.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

static unsigned char pat(size_t i) { return (unsigned char)((i * 131 + 7) & 0xff); }
static void die(const char *what) { fprintf(stderr, "shm_helper: %s: %s\n", what, strerror(errno)); exit(1); }

int main(int argc, char **argv) {
  if (argc < 3) { fprintf(stderr, "usage: shm_helper MODE ARG [SIZE]\n"); return 2; }
  const char *mode = argv[1];
  size_t size = argc > 3 ? strtoull(argv[3], 0, 10) : 0;
  if (!strcmp(mode, "create")) {
    char *name = strdup(argv[2]);
    int fd = mkstemp(name);
    if (fd < 0) die("mkstemp");
    int rc = posix_fallocate(fd, 0, size);
    if (rc) { errno = rc; die("posix_fallocate"); }
    unsigned char *p = mmap(0, size, PROT_READ | PROT_WRITE, MAP_SHARED, fd, 0);
    if (p == MAP_FAILED) die("mmap");
    for (size_t i = 0; i < size; i++) p[i] = pat(i);
    if (msync(p, size, MS_SYNC)) die("msync");
    printf("%s\n", name); fflush(stdout);
    char line[16]; if (!fgets(line, sizeof line, stdin)) { /* EOF also ends the wait */ }
    munmap(p, size); close(fd);
    return 0;
  }
  if (!strcmp(mode, "read")) {
    int fd = open(argv[2], O_RDWR);
    if (fd < 0) die("open");
    struct stat st; if (fstat(fd, &st)) die("fstat");
    if ((size_t)st.st_size != size) { fprintf(stderr, "size %lld != %zu\n", (long long)st.st_size, size); return 1; }
    unsigned char *p = mmap(0, size, PROT_READ | PROT_WRITE, MAP_SHARED, fd, 0);
    if (p == MAP_FAILED) die("mmap");
    for (size_t i = 0; i < size; i++)
      if (p[i] != pat(i)) { fprintf(stderr, "pattern mismatch at byte %zu\n", i); return 1; }
    printf("read ok %zu bytes\n", size);
    return 0;
  }
  if (!strcmp(mode, "unlink")) { if (unlink(argv[2])) die("unlink"); return 0; }
  if (!strcmp(mode, "access")) return access(argv[2], F_OK) == 0 ? 0 : 1;
  if (!strcmp(mode, "tiny")) {
    char *name = strdup(argv[2]);
    int fd = mkstemp(name);
    if (fd < 0) die("mkstemp");
    if (write(fd, "hello", 5) != 5) die("write");
    close(fd);
    printf("%s\n", name);
    return 0;
  }
  fprintf(stderr, "unknown mode %s\n", mode);
  return 2;
}
