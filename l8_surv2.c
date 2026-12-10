/* Monte Carlo: survival of even-survivors under odd-gap shifts with a sign per gap.
 * Shift s_m = +1 or -1 per gap; point dead iff (some s_m B_m = -1) and (some s_m B_m = +1).
 * Evaluates all 2^(MO-1) sign patterns on a training sample, re-checks the best on a test sample. */
#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
static uint64_t s=88172645463325252ull; static uint64_t rnd(){ s^=s<<13; s^=s>>7; s^=s<<17; return s; }
static int N, ME, MO;
static long sample(uint32_t *mm, uint32_t *mp, long want){
  long got=0; int o[64],e[64];
  while(got<want){
    uint64_t a=rnd(), b=rnd();
    for(int j=0;j<N;j++){ o[j]=(a>>j&1)?-1:1; e[j]=(b>>j&1)?-1:1; }
    int ok=1;
    for(int m=1;m<=ME&&ok;m++){ long P=0,Q=0; for(int j=0;j+m<N;j++){P+=o[j]*o[j+m];Q+=e[j]*e[j+m];} if(P+Q==0) ok=0; }
    if(!ok) continue;
    uint32_t xm=0,xp=0;
    for(int m=1;m<=MO;m++){ long v=0; for(int j=0;j+m<N;j++) v+=o[j]*e[j+m]; for(int j=0;j+m+1<N;j++) v+=e[j]*o[j+m+1];
      if(v==-1) xm|=1u<<(m-1); if(v==1) xp|=1u<<(m-1); }
    mm[got]=xm; mp[got]=xp; got++;
  }
  return got; }
static double surv(const uint32_t *mm,const uint32_t *mp,long n,uint32_t F){
  long alive=0;
  for(long i=0;i<n;i++){ uint32_t X=(mm[i]&~F)|(mp[i]&F), Y=(mp[i]&~F)|(mm[i]&F); alive += !(X && Y); }
  return (double)alive/n; }
int main(int argc,char**argv){
  N=atoi(argv[1]); long T=argc>2?atol(argv[2]):1000000; ME=(N+1)/2; MO=N/2;
  uint32_t *mm=malloc(4*T),*mp=malloc(4*T),*tm=malloc(4*T),*tp=malloc(4*T);
  sample(mm,mp,T); sample(tm,tp,T);
  double base=surv(mm,mp,T,0), best=base; uint32_t bF=0; double worst=base; uint32_t wF=0;
  for(uint32_t F=0;F<(1u<<(MO-1));F++){ double v=surv(mm,mp,T,F); if(v<best){best=v;bF=F;} if(v>worst){worst=v;wF=F;} }
  printf("n=%d  even-survivors sampled: %ld train + %ld test\n",N,T,T);
  printf("all same sign      : train %.4f  test %.4f\n",base,surv(tm,tp,T,0));
  printf("best pattern  %05x: train %.4f  test %.4f   (bit m-1 set = gap m flipped)\n",bF,best,surv(tm,tp,T,bF));
  printf("worst pattern %05x: train %.4f  test %.4f\n",wF,worst,surv(tm,tp,T,wF));
  uint32_t alt=0; for(int m=1;m<=MO;m++) if(m&1) alt|=1u<<(m-1); alt&=(1u<<(MO-1))-1;
  printf("alternating   %05x: test %.4f\n",alt,surv(tm,tp,T,alt));
  return 0; }
