/* Check: Godfrey's sum with each factor A_i replaced by A_i + c_i (+ affine terms)
 * still gives 2*L(2,n).  Brute force over all x in {+-1}^{2n}, n <= 12. */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
typedef __int128 i128;
static void pr(i128 v){ char b[64]; int k=63; b[k]=0; int neg=v<0; unsigned __int128 u=neg?-(unsigned __int128)v:(unsigned __int128)v;
  if(!u) b[--k]='0'; while(u){ b[--k]='0'+(int)(u%10); u/=10; } if(neg) b[--k]='-'; printf("%s",b+k); }
int main(int argc,char**argv){
  int n=atoi(argv[1]); int mode=atoi(argv[2]); /* 0 plain, 1 odd gaps +1, 2 random const+linear on all */
  int P=2*n; srand(12345);
  long cst[64]; long lin[64][64]; memset(cst,0,sizeof cst); memset(lin,0,sizeof lin);
  for(int i=2;i<=n+1;i++){
    if(mode==1 && (i&1)) cst[i]=1;
    if(mode==2){ cst[i]=rand()%7-3; for(int p=0;p<P;p++) lin[i][p]=rand()%5-2; }
  }
  i128 S=0; int x[64];
  for(unsigned long X=0; X<(1ul<<P); X++){
    int sg=1; for(int p=0;p<P;p++){ x[p]=(X>>p&1)?-1:1; sg*=x[p]; }
    i128 t=sg;
    for(int i=2;i<=n+1;i++){ long a=cst[i]; for(int k=0;k+i<P;k++) a+=x[k]*x[k+i]; for(int p=0;p<P;p++) a+=lin[i][p]*x[p]; t*=a; if(!t) break; }
    S+=t;
  }
  /* V = 2L = S / 2^{2n} */
  printf("n=%d mode=%d  S/2^(2n) = ", n, mode); pr(S>>P); printf("   (remainder %d)\n", (int)(S & ((((i128)1)<<P)-1)) );
  return 0;
}
