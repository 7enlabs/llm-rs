/* One thread streaming read of 400 MB. This is the ceiling every kernel is measured
 * against.
 *
 * The first version read four bytes out of every 64-byte line but still counted all
 * 400 MB, so it reported 32.6 GB/s for a loop that was really latency bound on sparse
 * touches. A plain kernel loop with four accumulators reaches 43 GB/s on the same box,
 * which is the number a matmul should be held against. This version reads every byte. */
#include <stdio.h>
#include <stdlib.h>
#include <time.h>
#include <string.h>
#include <stdint.h>
#include <stdio.h>
int main(int argc,char**argv){
  size_t n = 400ul*1024*1024;
  unsigned char *p = malloc(n);
  if(!p){ fprintf(stderr,"stream_bw: cannot allocate %zu bytes\n", n); return 1; }
  memset(p, 1, n);
  int reps = argc>1?atoi(argv[1]):5;
  double best=1e9;
  for(int r=0;r<reps;r++){
    struct timespec a,b; clock_gettime(CLOCK_MONOTONIC,&a);
    uint64_t s0=0,s1=0,s2=0,s3=0;
    const uint64_t *q = (const uint64_t*)p;
    size_t words = n/8, i = 0;
    for(; i+4<=words; i+=4){ s0+=q[i]; s1+=q[i+1]; s2+=q[i+2]; s3+=q[i+3]; }
    uint64_t s = s0+s1+s2+s3;
    clock_gettime(CLOCK_MONOTONIC,&b);
    double dt=(b.tv_sec-a.tv_sec)+(b.tv_nsec-a.tv_nsec)/1e9;
    if(dt<best) best=dt;
    if(s==0xdeadbeef) printf("x");
  }
  printf("one thread streaming read: %.1f GB/s (400 MB in %.1f ms)\n", 400.0/1000.0/best, best*1000);
  return 0;
}
