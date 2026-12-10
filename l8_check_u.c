/* Check the paired, shifted per-point value
 *   U(o,e) = sign * 2^30-style:  U = 1/2 sign * prod_m E_m * [ prod_m (B_m+1) + prod_m (B_m-1) ]
 * in parity coordinates:  sum over o,e with bit0 = 0 of 4*U  ==  2^(2n) * 2 L(2,n)
 * Also checks the halved form  U = sign * 2^(ME+MO-1) * prod(E/2) * [prod(b+1)+prod(b)], b=(B-1)/2. */
#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
typedef __int128 i128;
static int popc(uint32_t x){ return __builtin_popcount(x); }
static uint32_t msk(int L){ return L>=32?0xffffffffu:((1u<<L)-1u); }
static int rowP(uint32_t r,int m,int N){ int L=N-m; return L-2*popc((r^(r>>m))&msk(L)); }
static int oddB(uint32_t o,uint32_t e,int m,int N){ int L1=N-m,L2=N-m-1; int A=L1-2*popc((o^(e>>m))&msk(L1)); if(L2>0) A+=L2-2*popc((e^(o>>(m+1)))&msk(L2)); return A; }
static void pr(i128 v){ char b[64]; int k=63; b[k]=0; int neg=v<0; unsigned __int128 u=neg?-(unsigned __int128)v:(unsigned __int128)v;
  if(!u) b[--k]='0'; while(u){ b[--k]='0'+(int)(u%10); u/=10; } if(neg) b[--k]='-'; printf("%s",b+k); }
int main(int argc,char**argv){
  int N=atoi(argv[1]); int ME=(N+1)/2, MO=N/2;
  i128 ST=0, SU=0, SH=0;
  for(uint32_t o=0;o<(1u<<N);o+=2) for(uint32_t e=0;e<(1u<<N);e+=2){
    int sg=((popc(o)+popc(e))&1)?-1:1;
    i128 pe=1, ph=1; int z=0;
    for(int m=1;m<=ME;m++){ int E=rowP(o,m,N)+rowP(e,m,N); if(!E){z=1;break;} pe*=E; ph*=E/2; }
    if(z) continue;
    i128 pb=1, pp=1, pm=1, hp=1, hm=1;
    for(int m=1;m<=MO;m++){ int B=oddB(o,e,m,N); pb*=B; pp*=(B+1); pm*=(B-1); int b=(B-1)/2; if((B-1)%2) { printf("parity!\n"); return 1; } hp*=(b+1); hm*=b; }
    ST += sg*pe*pb;
    i128 twoU = sg*pe*(pp+pm);          /* 2U */
    if(twoU & 1){ printf("odd 2U!\n"); return 1; }
    SU += twoU/2;
    SH += sg*ph*(hp+hm);                 /* U / 2^(ME+MO-1) */
  }
  int sh=ME+MO-1;
  printf("n=%d  4*sum T /2^(2n) = ", N); pr((4*ST)>>(2*N));
  printf("   4*sum U /2^(2n) = "); pr((4*SU)>>(2*N));
  printf("   halved form: "); pr(((4*SH)<<sh)>>(2*N));
  printf("   (exact: %s)\n", ((4*SU)&((((i128)1)<<(2*N))-1))==0 && SU==(SH<<sh) ? "yes":"NO");
  return 0;
}
