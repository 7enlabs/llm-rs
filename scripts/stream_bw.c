/* One thread streaming read of 400 MB. This is the ceiling every kernel is
 * measured against; on the work box it reads 32.6 GB/s, which puts a 390 MB
 * model at 12 ms per token and 83 tok/s. */
#include <stdio.h>
#include <stdlib.h>
#include <time.h>
#include <string.h>
int main(int argc,char**argv){
  size_t n = 400ul*1024*1024; // 400 MB
  unsigned char *p = malloc(n);
  memset(p, 1, n);
  int reps = argc>1?atoi(argv[1]):3;
  double best=1e9;
  for(int r=0;r<reps;r++){
    struct timespec a,b; clock_gettime(CLOCK_MONOTONIC,&a);
    unsigned long long s=0;
    for(size_t i=0;i<n;i+=64){ s += p[i]; s += p[i+16]; s += p[i+32]; s += p[i+48]; }
    clock_gettime(CLOCK_MONOTONIC,&b);
    double dt=(b.tv_sec-a.tv_sec)+(b.tv_nsec-a.tv_nsec)/1e9;
    if(dt<best) best=dt;
    if(s==0xdeadbeef) printf("x");
  }
  printf("one thread streaming read: %.1f GB/s (400 MB in %.1f ms)\n", 400.0/1000.0/best, best*1000);
  return 0;
}
