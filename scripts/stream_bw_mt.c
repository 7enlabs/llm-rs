// Multi-thread DRAM ceiling: how much bandwidth the box can actually deliver.
// gcc -O2 -o stream_bw_mt stream_bw_mt.c -lpthread && ./stream_bw_mt 1 2 4
// Ceiling test, N threads: how many GB/s can this box actually stream?
// Each thread walks its own 400 MB buffer, sums it, reports the total rate.
#include <pthread.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#define MB 400
typedef struct { int id; double gbs; } Arg;

static void* run(void* p) {
  Arg* a = (Arg*)p;
  size_t n = (size_t)MB << 20;
  float* buf = aligned_alloc(64, n); if (buf == NULL) { perror("aligned_alloc"); a->gbs = -1; return NULL; }
  memset(buf, 1, n);
  struct timespec t0, t1;
  clock_gettime(CLOCK_MONOTONIC, &t0);
  float acc = 0;
  for (size_t i = 0; i < n / sizeof(float); i += 16) acc += buf[i];
  clock_gettime(CLOCK_MONOTONIC, &t1);
  double s = (t1.tv_sec - t0.tv_sec) + (t1.tv_nsec - t0.tv_nsec) / 1e9;
  a->gbs = (double)n / s / 1e9;
  free(buf);
  if (acc == 42.0f) fprintf(stderr, "x");
  return NULL;
}

int main(int argc, char** argv) {
  int threads = argc > 1 ? atoi(argv[1]) : 1;
  pthread_t th[16];
  Arg ar[16];
  // gbs is written by the thread, so an older cppcheck calls the join below a read of an
  // uninitialised value. It also protects the total if a thread ever fails to start.
  for (int i = 0; i < threads; i++) { ar[i].id = i; ar[i].gbs = 0; pthread_create(&th[i], NULL, run, &ar[i]); }
  double total = 0;
  // gbs is written inside the thread; the initialisation above is for a thread that never
  // starts, and older cppcheck cannot see through pthread_create to prove the write.
  // cppcheck-suppress uninitvar
  for (int i = 0; i < threads; i++) { pthread_join(th[i], NULL); total += ar[i].gbs; }
  printf("%d threads: %.1f GB/s total (%.1f GB/s each)\n", threads, total, total / threads);
  return 0;
}
