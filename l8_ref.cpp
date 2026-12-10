// Independent reference for langford8 --raw, rows held in 64 bits (valid for N <= 32).
//   ref9 N V0 VC B0 NB : sum over u in [B0*256,(B0+NB)*256), vhi in [V0,V0+VC), e_lo in [0,128),
//                        v = vhi<<7|el < u, of 2*U(o,e) mod 2^160
//   ref9 N diag        : sum over all u of U(o(u), u<<1)
//   U = sign * 2^(N-1) * prod_m (E_m/2) * [ prod_m (b_m+1) + prod_m b_m ],  b = (B-1)/2.
// Plain scalar code: +-1 arrays, no popcount tricks, no tables.
#include <cstdio>
#include <cstdlib>
#include <cstdint>
#include <cstring>
#include <thread>
#include <vector>
struct Z { uint32_t w[5]; };
static void zone(Z&z){ memset(&z,0,sizeof z); z.w[0]=1; }
static void zneg(Z&z){ uint64_t c=1; for(int k=0;k<5;k++){ uint64_t t=(uint64_t)(uint32_t)~z.w[k]+c; z.w[k]=(uint32_t)t; c=t>>32; } }
static void zmul(Z&z,int f){ uint32_t a=(uint32_t)(f<0?-f:f); uint64_t c=0; for(int k=0;k<5;k++){ uint64_t t=(uint64_t)z.w[k]*a+c; z.w[k]=(uint32_t)t; c=t>>32; } if(f<0) zneg(z); }
static void zadd(Z&z,const Z&x){ uint64_t c=0; for(int k=0;k<5;k++){ uint64_t t=(uint64_t)z.w[k]+x.w[k]+c; z.w[k]=(uint32_t)t; c=t>>32; } }
static void zshl(Z&z,int s){ for(int i=0;i<s;i++){ uint32_t c=0; for(int k=0;k<5;k++){ uint32_t v=z.w[k]; z.w[k]=(v<<1)|c; c=v>>31; } } }
// o(u): the N-bit row whose bit (N-1-i) is bit i of F = u<<1, negated if its bit 0 is set
static uint64_t o_of_u(uint64_t u,int N){
    uint64_t F=u<<1, rv=0; for(int i=0;i<N;i++) if(F>>i&1) rv|=1ull<<(N-1-i);
    uint64_t ALL=(N==64)?~0ull:((1ull<<N)-1ull); return (rv&1ull)?(rv^ALL):rv; }
static Z U(uint64_t o,uint64_t e,int N){
    int ME=(N+1)/2, MO=N/2; int x[64],y[64]; int neg=0;
    for(int j=0;j<N;j++){ x[j]=(o>>j&1)?-1:1; y[j]=(e>>j&1)?-1:1; if(x[j]<0) neg^=1; if(y[j]<0) neg^=1; }
    Z zp,zm; zone(zp); zone(zm);
    for(int m=1;m<=MO;m++){ int B=0; for(int j=0;j+m<N;j++) B+=x[j]*y[j+m]; for(int j=0;j+m+1<N;j++) B+=y[j]*x[j+m+1];
        int b=(B-1)/2; zmul(zp,b+1); zmul(zm,b); }
    zadd(zp,zm);
    for(int m=1;m<=ME;m++){ int E=0; for(int j=0;j+m<N;j++) E+=x[j]*x[j+m]+y[j]*y[j+m]; zmul(zp,E/2); }
    if(neg) zneg(zp);
    zshl(zp,N-1); return zp; }
int main(int argc,char**argv){
    int N=atoi(argv[1]); const int K=7;
    Z tot; memset(&tot,0,sizeof tot);
    int T=std::thread::hardware_concurrency(); if(T>8) T=8;
    std::vector<Z> part(T); std::vector<std::thread> th;
    if(!strcmp(argv[2],"diag")){
        uint64_t nu=1ull<<(N-1);
        for(int t=0;t<T;t++) th.emplace_back([&,t]{ Z a; memset(&a,0,sizeof a);
            for(uint64_t u=t;u<nu;u+=T){ Z x=U(o_of_u(u,N),u<<1,N); zadd(a,x); } part[t]=a; });
    } else {
        long long V0=atoll(argv[2]); int VC=atoi(argv[3]); long long B0=atoll(argv[4]); int NB=atoi(argv[5]);
        for(int t=0;t<T;t++) th.emplace_back([&,t]{ Z a; memset(&a,0,sizeof a);
            for(uint64_t u=(uint64_t)B0*256+t; u<(uint64_t)(B0+NB)*256; u+=T){
                uint64_t o=o_of_u(u,N);
                for(long long vh=V0; vh<V0+VC; vh++) for(int el=0;el<128;el++){
                    uint64_t v=((uint64_t)vh<<K)|el; if(v>=u) continue;
                    Z x=U(o,v<<1,N); zshl(x,1); zadd(a,x); } }
            part[t]=a; });
    }
    for(auto&x:th) x.join(); for(auto&p:part) zadd(tot,p);
    printf("REF=%08x:%08x:%08x:%08x:%08x\n",tot.w[4],tot.w[3],tot.w[2],tot.w[1],tot.w[0]);
}
