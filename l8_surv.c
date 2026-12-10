/* Monte Carlo at n: survival of (o,e) points, current (even gaps only) vs shifted
 * odd gaps (B_m + 1), and magnitude of the product of halved factors. */
#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <math.h>
static uint64_t s=88172645463325252ull; static uint64_t rnd(){ s^=s<<13; s^=s>>7; s^=s<<17; return s; }
int main(int argc,char**argv){
  int N=atoi(argv[1]); int MO_test=argc>2?atoi(argv[2]):N/2; long T=4000000;
  int ME=(N+1)/2, MO=N/2; int o[64],e[64];
  long sEven=0, sBoth=0, sBothT=0, big63=0, big31=0, sEither=0; double lg=0, lg2=0;
  for(long t=0;t<T;t++){
    uint64_t a=rnd(), b=rnd();
    for(int j=0;j<N;j++){ o[j]=(a>>j&1)?-1:1; e[j]=(b>>j&1)?-1:1; }
    int ok=1; long E[40], B[40];
    for(int m=1;m<=ME;m++){ long P=0,Q=0; for(int j=0;j+m<N;j++){P+=o[j]*o[j+m];Q+=e[j]*e[j+m];} E[m]=P+Q; if(!E[m]) ok=0; }
    if(!ok) continue; sEven++;
    int okA=1, okT=1;
    for(int m=1;m<=MO;m++){ long v=0; for(int j=0;j+m<N;j++) v+=o[j]*e[j+m]; for(int j=0;j+m+1<N;j++) v+=e[j]*o[j+m+1]; B[m]=v+1;
      if(!B[m]){ okA=0; if(m<=MO_test) okT=0; } }
    if(okT) sBothT++;
    { int lp=1,lm=1; for(int m=1;m<=MO_test;m++){ if(B[m]==0) lp=0; if(B[m]==2) lm=0; } if(lp||lm) sEither++; }
    if(!okA) continue; sBoth++;
    double L=0; for(int m=1;m<=ME;m++) L+=log2(fabs(E[m]/2.0)); for(int m=1;m<=MO;m++) L+=log2(fabs(B[m]/2.0));
    lg+=L; lg2+=L*L; if(L>62.9) big63++; if(L>30.9) big31++;
  }
  double mu=lg/sBoth, sd=sqrt(lg2/sBoth-mu*mu);
  printf("n=%d  surv(even only)=%.4f  surv(even + all %d shifted odd)=%.4f  surv(even + odd m<=%d)=%.4f\n",
    N, (double)sEven/T, MO, (double)sBoth/T, MO_test, (double)sBothT/T);
  printf("      either sign survives (tested gaps): %.4f  -> drain reduction vs even-only: %.2fx\n",(double)sEither/T,(double)sEven/sEither);
  printf("      among survivors: log2|prod of halves| mean %.1f sd %.1f; >63 bits %.5f; >31 bits %.4f\n", mu, sd, (double)big63/sBoth, (double)big31/sBoth);
  return 0;
}
