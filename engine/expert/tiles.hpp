#pragma once
#include "../ggml/src/ggml-cpu/tiled/tiled-kernel.h"
#include <cassert>
#include <memory>
#include <functional>
namespace ex5 {
// The unpack routines below are from ggml-cpu/tiled/tiled.cpp in this tree (MIT).
// The standalone worker uses F16C directly, without a ggml runtime context.
static void tiled_unpack_src0(const block_q4_K * rows, int64_t row_stride, int n_rows, tiled_tile_src0 * tile, int num_k) {
    assert(n_rows <= TILED_TILE_ROWS);
    constexpr int NB = 8; // 32-wide subblocks
    // 12-byte packed scale/min decode, same extraction as the reference kernels
    static const uint32_t kmask1 = 0x3f3f3f3f;
    static const uint32_t kmask2 = 0x0f0f0f0f;
    static const uint32_t kmask3 = 0x03030303;

    const int qk_stride = num_k * TILED_TILE_K;
    const int nb_stride = NB * num_k;
    for (int slab = 0; slab < num_k; slab++) {
        for (int r = 0; r < n_rows; r++) {
            const int d_off = slab * TILED_MICRO + r;
            const int q_off = r * qk_stride + slab * TILED_TILE_K;
            const int s_off = r * nb_stride + slab * NB;
            const block_q4_K & x = rows[r * row_stride + slab];

            tile->d[d_off]    = _cvtsh_ss(x.data.data.d);
            tile->dmin[d_off] = _cvtsh_ss(x.data.data.dmin);

            uint32_t utmp[4];
            memcpy(utmp, x.scales, 12);
            utmp[3] = ((utmp[2] >> 4) & kmask2) | (((utmp[1] >> 6) & kmask3) << 4);
            const uint32_t uaux = utmp[1] & kmask1;
            utmp[1] = (utmp[2] & kmask2) | (((utmp[0] >> 6) & kmask3) << 4);
            utmp[2] = uaux;
            utmp[0] &= kmask1;

            const uint8_t * scales = (const uint8_t *) &utmp[0];
            const uint8_t * mins = (const uint8_t *) &utmp[2];
            for (int s = 0; s < NB; s++) {
                tile->scales[s_off + s] = (int32_t) scales[s];
                tile->mins[s_off + s] = (int32_t) mins[s];
            }

            // extract the 4-bit codes (low 4 + high 4), same extraction as the reference kernels
            uint8_t * q = &tile->q[q_off];
            tiled_unpk_nib4(x.qs + 0,  q + 0,   q + 32);
            tiled_unpk_nib4(x.qs + 32, q + 64,  q + 96);
            tiled_unpk_nib4(x.qs + 64, q + 128, q + 160);
            tiled_unpk_nib4(x.qs + 96, q + 192, q + 224);
        }
    }
}

static void tiled_unpack_src0(const block_q5_K * rows, int64_t row_stride, int n_rows, tiled_tile_src0 * tile, int num_k) {
    assert(n_rows <= TILED_TILE_ROWS);
    constexpr int NB = 8; // 32-wide subblocks
    // 12-byte packed scale/min decode, same extraction as the reference kernels
    static const uint32_t kmask1 = 0x3f3f3f3f;
    static const uint32_t kmask2 = 0x0f0f0f0f;
    static const uint32_t kmask3 = 0x03030303;

    const int qk_stride = num_k * TILED_TILE_K;
    const int nb_stride = NB * num_k;
    for (int slab = 0; slab < num_k; slab++) {
        for (int r = 0; r < n_rows; r++) {
            const int d_off = slab * TILED_MICRO + r;
            const int q_off = r * qk_stride + slab * TILED_TILE_K;
            const int s_off = r * nb_stride + slab * NB;
            const block_q5_K & x = rows[r * row_stride + slab];

            tile->d[d_off]    = _cvtsh_ss(x.data.data.d);
            tile->dmin[d_off] = _cvtsh_ss(x.data.data.dmin);

            uint32_t utmp[4];
            memcpy(utmp, x.scales, 12);
            utmp[3] = ((utmp[2] >> 4) & kmask2) | (((utmp[1] >> 6) & kmask3) << 4);
            const uint32_t uaux = utmp[1] & kmask1;
            utmp[1] = (utmp[2] & kmask2) | (((utmp[0] >> 6) & kmask3) << 4);
            utmp[2] = uaux;
            utmp[0] &= kmask1;

            const uint8_t * scales = (const uint8_t *) &utmp[0];
            const uint8_t * mins = (const uint8_t *) &utmp[2];
            for (int s = 0; s < NB; s++) {
                tile->scales[s_off + s] = (int32_t) scales[s];
                tile->mins[s_off + s] = (int32_t) mins[s];
            }

            // extract the 5-bit codes (4 low bits + 1 high bit), same as the generic kernels:
            // 64-element chunk j uses qh bits 2j (low 32) and 2j+1 (high 32); OR adds the 5th bit
            // (no overlap with the 4-bit codes, identical to the reference ADD)
            uint8_t * q = &tile->q[q_off];
            tiled_unpk_nib4(x.qs + 0,  q + 0,   q + 32);
            tiled_unpk_nib4(x.qs + 32, q + 64,  q + 96);
            tiled_unpk_nib4(x.qs + 64, q + 128, q + 160);
            tiled_unpk_nib4(x.qs + 96, q + 192, q + 224);
            tiled_unpk_or<0, 4, 1>(q + 0,   x.qh);
            tiled_unpk_or<1, 4, 1>(q + 32,  x.qh);
            tiled_unpk_or<2, 4, 1>(q + 64,  x.qh);
            tiled_unpk_or<3, 4, 1>(q + 96,  x.qh);
            tiled_unpk_or<4, 4, 1>(q + 128, x.qh);
            tiled_unpk_or<5, 4, 1>(q + 160, x.qh);
            tiled_unpk_or<6, 4, 1>(q + 192, x.qh);
            tiled_unpk_or<7, 4, 1>(q + 224, x.qh);
        }
    }
}

static void tiled_unpack_src0(const block_q6_K * rows, int64_t row_stride, int n_rows, tiled_tile_src0 * tile, int num_k) {
    assert(n_rows <= TILED_TILE_ROWS);
    constexpr int NB = 16; // 16-wide subblocks
    const int qk_stride = num_k * TILED_TILE_K;
    const int nb_stride = NB * num_k;
    for (int slab = 0; slab < num_k; slab++) {
        for (int r = 0; r < n_rows; r++) {
            const int d_off = slab * TILED_MICRO + r;
            const int q_off = r * qk_stride + slab * TILED_TILE_K;
            const int s_off = r * nb_stride + slab * NB;
            const block_q6_K & x = rows[r * row_stride + slab];
            tile->d[d_off] = _cvtsh_ss(x.d);

            // 6-bit code = 4 low bits (ql) | 2 high bits (qh); see ggml_vec_dot_q6_K_q8_K_generic
            // per half the lanes are [ql lo(0:32)] [ql lo(32:64)] [ql hi(0:32)] [ql hi(32:64)]
            uint8_t * q = &tile->q[q_off];
            for (int half = 0; half < 2; half++) {
                uint8_t * out = q + 128 * half;
                tiled_unpk_nib4(x.ql + 64 * half + 0,  out + 0,  out + 64);
                tiled_unpk_nib4(x.ql + 64 * half + 32, out + 32, out + 96);
                tiled_unpk_or<0, 4, 3>(out + 0,  x.qh + 32 * half);
                tiled_unpk_or<2, 4, 3>(out + 32, x.qh + 32 * half);
                tiled_unpk_or<4, 4, 3>(out + 64, x.qh + 32 * half);
                tiled_unpk_or<6, 4, 3>(out + 96, x.qh + 32 * half);
            }
            // scale is a plain int8 per 16-element subblock (16 per 256-K)
            for (int s = 0; s < NB; s++) { tile->scales[s_off + s] = (int32_t) (int8_t) x.scales[s]; }
        }
    }
}

static void tiled_unpack_src1_q8_K(const block_q8_K * const * rows, int n_rows, tiled_tile_src1 * tile,
                                   int kblk, int num_k) {
    assert(n_rows <= TILED_TILE_ROWS);
    const int n_padded = (n_rows + TILED_MICRO - 1) & ~(TILED_MICRO - 1);
    const int bs_stride = (num_k == 1) ? TILED_TILE_ROWS : TILED_MICRO;
    const int n16 = TILED_TILE_K / TILED_MICRO;
    // natural [row][k] fill, zero-pad ragged tail; codes stay natural here, the driver
    // repacks them just-in-time via tiled_repack_src1 (per 16-row band on the standard path,
    // the whole chunk on the narrow path) so each repacked region is L1-hot for its uses
    for (int slab = 0; slab < num_k; slab++) {
        const int q_off = slab * TILED_TILE_K;
        for (int r = 0; r < n_padded; r++) {
            if (r < n_rows) {
                memcpy(&tile->q[r * (num_k * TILED_TILE_K) + q_off], rows[r][kblk + slab].qs, TILED_TILE_K);
            } else {
                memset(&tile->q[r * (num_k * TILED_TILE_K) + q_off], 0, TILED_TILE_K);
            }
        }
        // d and bsums (ISA-independent)
        for (int r = 0; r < n_padded; r++) {
            if (r < n_rows) {
                const block_q8_K & x = rows[r][kblk + slab];
                for (int s = 0; s < n16; s++) { tile->bsums[(slab * n16 + s) * bs_stride + r] = (int32_t) x.bsums[s]; }
                tile->d[slab * TILED_MICRO + r] = x.d;
            } else {
                for (int s = 0; s < n16; s++) { tile->bsums[(slab * n16 + s) * bs_stride + r] = 0; }
                tile->d[slab * TILED_MICRO + r] = 0.0f;
            }
        }
    }
}


using Rows = std::vector<const block_q8_K*>;
template<class B,int S,bool M,int Bias,bool Corr>
static void tiled_proj(Mat mat,u32 e,const Rows &rows,int d,int h,float *out,tiled_ws &w){
    const int m=int(rows.size());
    const auto *base=reinterpret_cast<const B*>(mat.data+e*mat.stride);
    for(int r=0;r<h;r+=256){
        int n=std::min(256,h-r);
        memset(w.acc,0,sizeof w.acc);
        for(int k=0;k<d/256;k++){
            tiled_unpack_src0(base+r*(d/256)+k,d/256,n,&w.src0,1);
            tiled_repack_src0<S>(&w.src0,n,1,Bias,Corr);
            tiled_unpack_src1_q8_K(rows.data(),m,&w.src1,k,1);
            for(int j=0;j<m;j+=16){
                tiled_repack_src1(&w.src1,j,1,Corr);
                for(int i=0;i<n;i+=16)
                    tiled_run_microtile<S,M,Bias,Corr>(w.src0,w.src1,i,j,1,0,w.acc,256);
            }
        }
        for(int i=0;i<n;i++)for(int j=0;j<m;j++)out[j*h+r+i]=w.acc[i*256+j];
    }
}
static void proj(Mat a,u32 e,const Rows &x,int d,int h,float *y,bool tile,tiled_ws &w){
    if(!tile){
        for(size_t j=0;j<x.size();j++)for(int i=0;i<h;i++)
            y[j*h+i]=a.dot(d,e,i,reinterpret_cast<const Byte*>(x[j]));
    }else if(a.bits==4)tiled_proj<block_q4_K,32,true,0,false>(a,e,x,d,h,y,w);
    else if(a.bits==5)tiled_proj<block_q5_K,32,true,0,false>(a,e,x,d,h,y,w);
    else tiled_proj<block_q6_K,16,false,32,true>(a,e,x,d,h,y,w);
}
// Add each contribution in the router order, including across host boundaries.
inline void reduce_parts(const Batch &b,float *dst,u32 d){
    for(size_t k=0;k<b.jobs.size();k++){
        float *y=dst+b.jobs[k].token*d;
        for(u32 i=0;i<d;i++)y[i]+=b.parts[k*d+i];
    }
}
inline void combine(const Batch &b,const Batch &peer,float *y,u32 d){
    if(b.parts.empty()){
        for(size_t i=0;i<peer.out.size();i++)y[i]=b.out[i]+peer.out[i];
    }else{
        memcpy(y,peer.out.data(),peer.out.size()*4);
        reduce_parts(b,y,d);
    }
}
inline bool eval_tiles(const Layer &l,Batch &b,const std::function<bool()> &done={}){
    const u32 d=l.r.dim,h=l.r.ff;
    b.parts.resize(b.jobs.size()*d);
    std::vector<std::vector<size_t>> groups(l.r.count);
    std::vector<u32> active;
    for(size_t k=0;k<b.jobs.size();k++){
        auto e=b.jobs[k].expert;
        if(groups[e].empty())active.push_back(e);
        groups[e].push_back(k);
    }
    std::atomic<size_t> next{0};
    std::atomic<bool> failed{false},aborted{false};
    auto task=[&]{
      try{
        auto w=std::make_unique<tiled_ws>();
        std::vector<float> gate,up,down,z(h);
        std::vector<block_q8_K> q;
        Rows rows;
        for(size_t idx;(idx=next++)<active.size();){
            if(done && done()){aborted=true;return;}
            const u32 e=active[idx];
            const auto &g=groups[e];
            for(size_t off=0;off<g.size();off+=128){
                const size_t m=std::min<size_t>(128,g.size()-off);
                rows.resize(m);gate.resize(h*m);up.resize(h*m);down.resize(d*m);q.resize(m*(h/256));
                for(size_t j=0;j<m;j++)rows[j]=reinterpret_cast<const block_q8_K*>(b.x.data()+b.jobs[g[off+j]].token*qsize(d));
                proj(l.w[0],e,rows,d,h,gate.data(),b.tile[e],*w);
                proj(l.w[1],e,rows,d,h,up.data(),b.tile[e],*w);
                for(size_t j=0;j<m;j++){
                    ggml_vec_swiglu_f32(h,z.data(),gate.data()+j*h,up.data()+j*h);
                    auto *row=q.data()+j*(h/256);
                    quantize_row_q8_K_ref(z.data(),row,h);
                    rows[j]=row;
                }
                proj(l.w[2],e,rows,h,d,down.data(),b.tile[e],*w);
                for(size_t j=0;j<m;j++){
                    const size_t k=g[off+j];
                    for(u32 i=0;i<d;i++)b.parts[k*d+i]=down[j*d+i]*b.jobs[k].score;
                }
            }
        }
      }catch(...){failed=true;}
    };
    int nt=std::min<int>(threads(),int(active.size()));
    std::vector<std::thread> pool;pool.reserve(nt);
    try{for(int i=1;i<nt;i++)pool.emplace_back(task);}catch(const std::system_error&){}
    task();for(auto &p:pool)p.join();
    if(failed)throw std::bad_alloc();
    if(aborted)return false;
    reduce_parts(b,b.out.data(),d);
    return true;
}
}
