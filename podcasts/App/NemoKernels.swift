import Foundation

/// One causal Nemotron stream. All of the code below is compiled from the
/// signed app. No downloaded program or external GPU runtime is needed.
enum NemoKernels {
    static let source = """
#include <metal_stdlib>
using namespace metal;

// All weights and activations are row-major. Accumulate dot products in float.
inline float logistic(float v) { return 1.0f / (1.0f + exp(-v)); }

kernel void down(device const half *x [[buffer(0)]],
                 device const half *w [[buffer(1)]],
                 device const half *b [[buffer(2)]],
                 device half *y [[buffer(3)]],
                 constant uint4 &d [[buffer(8)]], uint t [[thread_position_in_grid]]) {
    uint ch=t%256, col=t/256%d.y, row=t/(256*d.y);
    float v=b[ch];
    for (uint u=0;u<3;u++) {
        uint a=2*row+u-2;
        if (a>=d.z) continue;
        for (uint j=0;j<3;j++) {
            uint k=2*col+j-2;
            if (k<d.x) {
                uint offset=(a*d.x+k)*d.w+(d.w==1 ? 0:ch);
                v=fma(float(x[offset]),float(w[9*ch+3*u+j]),v);
            }
        }
    }
    y[t]=half(d.w==1 ? max(0.0f,v):v);
}

kernel void point(device const half4 *x [[buffer(0)]],
                  device const half4 *w [[buffer(1)]],
                  device const half *b [[buffer(2)]],
                  device half *y [[buffer(3)]], uint t [[thread_position_in_grid]]) {
    uint col=t%256, row=t/256;
    float v=b[col];
    for (uint i=0;i<64;i++) v+=dot(float4(x[row*64+i]),float4(w[col*64+i]));
    y[t]=half(max(v,0.0f));
}

kernel void dense(device const half4 *x [[buffer(0)]],
                  device const half4 *w [[buffer(1)]],
                  device const half *b [[buffer(2)]],
                  device half *y [[buffer(3)]],
                  constant uint4 &d [[buffer(8)]], uint t [[thread_position_in_grid]]) {
    uint lane=t%32,row=t/32,width=d.x/4;
    float v=0;
    for (uint k=lane;k<width;k+=32) v+=dot(float4(x[k]),float4(w[row*width+k]));
    v=simd_sum(v);
    if (lane==0) {
        v+=d.y==2 ? float(y[row]):float(b[row]);
        y[row]=half(d.y==1?max(v,0.0f):v);
    }
}

// Match the training input's blockwise 8-bit round trip. Each SIMD group
// covers only 32 channels of one tick. Never pool over time or over phases.
kernel void rescale(device half *x [[buffer(0)]], uint t [[thread_position_in_grid]]) {
    float a=float(x[t]);
    float scale=float(half(max(simd_max(abs(a)),0.001f)/127.0f));
    x[t]=half(clamp(rint(a/scale),-127.0f,127.0f)*scale);
}

// The first eight tuned layers use four independent 80 ms histories. Share
// matrix reads across four phases without ever mixing their activations.
// The remaining layers run on phase 0 only. d.w is the output row stride.
kernel void linear16(device const half4 *x [[buffer(0)]],
                     device const half4 *w [[buffer(1)]],
                     device half *y [[buffer(2)]],
                     constant uint4 &d [[buffer(8)]], uint t [[thread_position_in_grid]]) {
    uint lane=t%32,row=t/32,width=d.x/4;
    float4 sum=0;
    for (uint k=lane;k<width;k+=32) {
        float4 vec=float4(w[row*width+k]);
        sum.x+=dot(float4(x[k]),vec);
        if (d.z==4) {
            sum.y+=dot(float4(x[width+k]),vec);
            sum.z+=dot(float4(x[2*width+k]),vec);
            sum.w+=dot(float4(x[3*width+k]),vec);
        }
    }
    sum=simd_sum(sum);
    if (lane==0) {
        for (uint p=0;p<d.z;p++) {
            uint i=p*d.w+row;
            float v=float(half(sum[p]));
            if (d.y==1) v*=logistic(v);
            if (d.y==2) v=0.5f*v+float(y[i]);
            if (d.y==3) v+=float(y[i]);
            y[i]=half(v);
        }
    }
}

// 64 elements per affine group, low nibble first. A SIMD group owns a row.
kernel void packed(device const half4 *x [[buffer(0)]],
                   device const uint *w [[buffer(1)]],
                   device const half *scales [[buffer(2)]],
                   device const half *biases [[buffer(3)]],
                   device half *y [[buffer(4)]],
                   constant uint4 &d [[buffer(8)]], uint t [[thread_position_in_grid]]) {
    uint lane=t%32,row=t/32,width=d.x/8;
    float v=0;
    for (uint k=lane;k<width;k+=32) {
        uint i=row*width+k, code=w[i];
        float s=scales[i/8], b=biases[i/8];
        uint4 shift=uint4(0,4,8,12);
        float4 lo=float4((uint4(code) >> shift) & 15u);
        float4 hi=float4((uint4(code>>16) >> shift) & 15u);
        v+=dot(float4(x[2*k]),lo*s+b)+dot(float4(x[2*k+1]),hi*s+b);
    }
    v=simd_sum(v);
    if (lane==0) {
        v=float(half(v));
        if (d.y==1) v*=logistic(v);
        if (d.y==2) v=0.5f*v+float(y[row]);
        if (d.y==3) v+=float(y[row]);
        y[row]=half(v);
    }
}

kernel void norm(device const half4 *x [[buffer(0)]],
                 device const half4 *scale [[buffer(1)]],
                 device const half4 *bias [[buffer(2)]],
                 device half4 *y [[buffer(3)]],
                 constant uint4 &d [[buffer(8)]], uint t [[thread_index_in_threadgroup]],
                 uint phase [[threadgroup_position_in_grid]]) {
    x+=phase*256;
    y+=phase*256;
    threadgroup float sums[8];
    float4 v=float4(x[t]);
    float total=simd_sum(dot(v,float4(1)));
    if (t%32==0) sums[t/32]=total;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float mean=simd_sum(t%32<8?sums[t%32]:0.0f)/1024.0f;
    v-=mean;
    float sq=simd_sum(dot(v,v));
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (t%32==0) sums[t/32]=sq;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float variance=simd_sum(t%32<8?sums[t%32]:0.0f)/1024.0f;
    v=v*rsqrt(variance+1e-5f)*float4(scale[t])+float4(bias[t]);
    if (d.x) v*=1.0f/(1.0f+exp(-v));
    y[t]=half4(v);
}

kernel void causal(device const half *x [[buffer(0)]],
                   device const half *w [[buffer(1)]],
                   device half *history [[buffer(2)]],
                   device half *y [[buffer(3)]], uint index [[thread_position_in_grid]]) {
    uint phase=index/1024, t=index%1024;
    x+=phase*2048;
    history+=phase*8192;
    y+=phase*1024;
    half h=half(float(x[t])*logistic(float(x[1024+t])));
    float v=float(h)*float(w[9*t+8]);
    for (uint k=0;k<8;k++) {
        half a=history[k*1024+t];
        v=fma(float(a),float(w[9*t+k]),v);
        if (k>0) history[(k-1)*1024+t]=a;
    }
    history[7*1024+t]=h;
    y[t]=half(v);
}

// 8 heads, 56 preceding tokens and one new token in a circular K/V cache.
kernel void scores(device const half4 *q [[buffer(0)]],
                   device const half4 *keys [[buffer(1)]],
                   device const half4 *pos [[buffer(2)]],
                   device const half4 *u [[buffer(3)]],
                   device const half4 *v [[buffer(4)]],
                   device float *out [[buffer(5)]],
                   constant uint4 &d [[buffer(8)]], uint t [[thread_position_in_grid]]) {
    uint phase=t/(8*57*32),h=t/(57*32)%8, time=t/32%57, i=32*h+t%32;
    q+=phase*256;
    keys+=phase*57*256;
    out+=phase*8*57;
    uint index=(d.x+time+1)%57;
    float a=dot(float4(q[i]+u[i]),float4(keys[index*256+i]));
    float b=dot(float4(q[i]+v[i]),float4(pos[time*256+i]));
    float value=(simd_sum(a)+simd_sum(b))*0.08838834765f;
    if (t%32==0) out[h*57+time]=time+d.x>=56 ? value:-1e10f;
}

kernel void attend(device const float *logits [[buffer(0)]],
                   device const half *values [[buffer(1)]],
                   device half *y [[buffer(2)]],
                   constant uint4 &d [[buffer(8)]],
                   uint head [[threadgroup_position_in_grid]], uint t [[thread_index_in_threadgroup]]) {
    threadgroup float weights[57];
    if (t<32) {
        float a=logits[head*57+t],b=t<25 ? logits[head*57+t+32]:-1e10f;
        float z=simd_max(max(a,b));
        a=exp(a-z); b=exp(b-z);
        float total=simd_sum(a+b);
        weights[t]=a/total;
        if (t<25) weights[t+32]=b/total;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint ch=head*128+t;
    values+=(head/8)*56*1024; // ch already includes the phase's first 1024 values
    float acc=0;
    for (uint j=0;j<57;j++) acc=fma(weights[j],float(values[((d.x+j+1)%57)*1024+ch]),acc);
    y[ch]=half(acc);
}

kernel void lstm(device const half *g [[buffer(0)]],
                 device half *h [[buffer(1)]], device half *c [[buffer(2)]],
                 uint i [[thread_position_in_grid]]) {
    float next=logistic(float(g[i+640]))*float(c[i])+logistic(float(g[i]))*tanh(float(g[i+1280]));
    c[i]=half(next);
    h[i]=half(logistic(float(g[i+1920]))*tanh(next));
}

kernel void joint(device const half *enc [[buffer(0)]],
                  device const half *prediction [[buffer(1)]],
                  device half *y [[buffer(2)]], uint t [[thread_position_in_grid]]) {
    y[t]=max(half(0),enc[t]+prediction[t]);
}
"""
}
