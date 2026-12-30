/* One causal float32 update on the CPU. No file I/O, labels or temporal lookahead.
 * Weights come from a validated fixed-width NumPy checkpoint. The Python caller
 * clears the history between streams. Disabled input columns are removed.
 */
#ifdef __APPLE__
#define ACCELERATE_NEW_LAPACK
#include <Accelerate/Accelerate.h>
#else
#include <cblas.h>
#endif
#include <stdint.h>
#include <math.h>
#include <string.h>
#include <time.h>

enum { H = 160, C = 6, HEADS = 12, INPUT = 2072 };

static inline uint64_t now_ns(void) {
#ifdef __APPLE__
    return clock_gettime_nsec_np(CLOCK_UPTIME_RAW);
#else
    struct timespec t;
    clock_gettime(CLOCK_MONOTONIC, &t);
    return (uint64_t)t.tv_sec*1000000000ull+t.tv_nsec;
#endif
}

static inline const float *linear(const float *p, const float *x, int n, float *y, int out) {
    const float *bias = p+n*out;
    memcpy(y,bias,sizeof(float)*out);
    cblas_sgemv(CblasRowMajor,CblasNoTrans,out,n,1.f,p,n,x,1,1.f,y,1);
    return bias+out;
}

static inline const float *layer_norm(const float *p, const float *x, float *y) {
    float avg=0.f, var=0.f;
    for (int j=0;j<H;j++) avg+=x[j];
    avg/=H;
    for (int j=0;j<H;j++) var+=(x[j]-avg)*(x[j]-avg);
    float inv=1.f/sqrtf(var/H+1.e-5f);
    for (int j=0;j<H;j++) y[j]=(x[j]-avg)*inv*p[j]+p[H+j];
    return p+2*H;
}

static inline void gelu(float *x) {
    for (int j=0;j<H;j++) x[j]*=.5f*(1.f+erff(.7071067811865475f*x[j]));
}

void updates(const float *weights, int mask, int n, const float *m, const int8_t *x,
             const int8_t *sound, float *history, float *result, int steps, float *elapsed) {
    float input[INPUT], y[H], joined[3*H], mix[H], tmp[H], scores[HEADS*C];
    for (int i=0;i<steps;i++) {
        uint64_t start=elapsed ? now_ns() : 0;
        int k=0;
        if (mask&1) for (int j=0;j<40;j++) input[k++]=m[40*i+j];
        if (mask&2) for (int j=0;j<1920;j++) input[k++]=x[1920*i+j];
        if (mask&4) for (int j=0;j<112;j++) input[k++]=sound[112*i+j];
        if (k!=n) return;
        for (int j=0;j<n;j++)
            input[j]=fminf(6.f,fmaxf(-6.f,(input[j]-weights[j])*weights[n+j]));
        const float *p=linear(weights+2*n,input,n,y,H);
        gelu(y);
        float *cache=history;
        for (int d=1;d<=4;d*=2) {
            memcpy(joined,cache,H*sizeof(float));
            memcpy(joined+H,cache+d*H,H*sizeof(float));
            p=layer_norm(p,y,joined+2*H);
            memmove(cache,cache+H,(2*d-1)*H*sizeof(float));
            memcpy(cache+(2*d-1)*H,joined+2*H,H*sizeof(float));
            cache+=2*d*H;
            p=linear(p,joined,3*H,mix,H);
            gelu(mix);
            p=linear(p,mix,H,tmp,H);
            for (int j=0;j<H;j++) y[j]+=tmp[j];
        }
        p=layer_norm(p,y,tmp);
        linear(p,tmp,H,scores,HEADS*C);
        for (int h=0;h<HEADS;h++) {
            for (int c=1;c<C;c++)
                *result++=scores[h*C+c]-scores[h*C];
        }
        if (elapsed) elapsed[i]=(now_ns()-start)*1.e-6f;
    }
}
