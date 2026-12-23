// The AVX2 operations DASH uses. On x86-64 with AVX2 these are the real intrinsics; elsewhere (Apple silicon and
// other ARM machines, older x86) they are written with GCC/Clang vector types, which become NEON or SSE code.
#pragma once
#if defined(__AVX2__) && defined(__FMA__) && !defined(DASH_PORTABLE)
#include <immintrin.h>
#else
#include <cmath>
#include <cstdint>
#include <cstring>
namespace dash_simd {
typedef float F8 __attribute__((vector_size(32)));
typedef int32_t I8 __attribute__((vector_size(32)));
typedef int16_t S16 __attribute__((vector_size(32)));
typedef float F4 __attribute__((vector_size(16)));
typedef int32_t I4 __attribute__((vector_size(16)));
struct Bytes8 { uint8_t v[8]; };
template <class T, class P> static inline T load(const P* p) { T v; std::memcpy(&v, p, sizeof v); return v; }
static inline F8 pick(I8 m, F8 a, F8 b) { return (F8)((m & (I8)a) | (~m & (I8)b)); }  // m ? a : b
}  // namespace dash_simd
#define __m256 dash_simd::F8
#define __m256i dash_simd::I8
#define __m128 dash_simd::F4
#define __m128i dash_simd::I4
#define _CMP_GT_OQ 1
#define _CMP_LT_OQ 2
#define DASH_OP static inline
DASH_OP __m256 _mm256_set1_ps(float x) { return __m256{x, x, x, x, x, x, x, x}; }
DASH_OP __m256i _mm256_set1_epi32(int x) { return __m256i{x, x, x, x, x, x, x, x}; }
DASH_OP __m256 _mm256_setzero_ps() { return __m256{}; }
DASH_OP __m256i _mm256_setzero_si256() { return __m256i{}; }
DASH_OP __m256 _mm256_setr_ps(float a, float b, float c, float d, float e, float f, float g, float h) { return __m256{a, b, c, d, e, f, g, h}; }
DASH_OP __m256 _mm256_loadu_ps(const float* p) { return dash_simd::load<__m256>(p); }
DASH_OP void _mm256_storeu_ps(float* p, __m256 v) { std::memcpy(p, &v, sizeof v); }
DASH_OP void _mm256_store_ps(float* p, __m256 v) { std::memcpy(p, &v, sizeof v); }
DASH_OP __m256i _mm256_loadu_si256(const __m256i* p) { return dash_simd::load<__m256i>(p); }
DASH_OP __m256 _mm256_add_ps(__m256 a, __m256 b) { return a + b; }
DASH_OP __m256 _mm256_sub_ps(__m256 a, __m256 b) { return a - b; }
DASH_OP __m256 _mm256_mul_ps(__m256 a, __m256 b) { return a * b; }
DASH_OP __m256 _mm256_div_ps(__m256 a, __m256 b) { return a / b; }
DASH_OP __m256 _mm256_fmadd_ps(__m256 a, __m256 b, __m256 c) { return a * b + c; }
DASH_OP __m256 _mm256_fmsub_ps(__m256 a, __m256 b, __m256 c) { return a * b - c; }
DASH_OP __m256 _mm256_fnmadd_ps(__m256 a, __m256 b, __m256 c) { return c - a * b; }
DASH_OP __m256 _mm256_min_ps(__m256 a, __m256 b) { return dash_simd::pick((__m256i)(a < b), a, b); }
DASH_OP __m256 _mm256_max_ps(__m256 a, __m256 b) { return dash_simd::pick((__m256i)(a > b), a, b); }
DASH_OP __m256 _mm256_sqrt_ps(__m256 a) { for (int i = 0; i < 8; i++) a[i] = std::sqrt(a[i]); return a; }
DASH_OP __m256 _mm256_rsqrt_ps(__m256 a) { for (int i = 0; i < 8; i++) a[i] = 1.f / std::sqrt(a[i]); return a; }
DASH_OP __m256 _mm256_and_ps(__m256 a, __m256 b) { return (__m256)((__m256i)a & (__m256i)b); }
DASH_OP __m256 _mm256_or_ps(__m256 a, __m256 b) { return (__m256)((__m256i)a | (__m256i)b); }
DASH_OP __m256 _mm256_andnot_ps(__m256 a, __m256 b) { return (__m256)(~(__m256i)a & (__m256i)b); }
DASH_OP __m256 _mm256_blendv_ps(__m256 a, __m256 b, __m256 m) { return dash_simd::pick((__m256i)m >> 31, b, a); }  // sign bit of m picks b
template <int OP> static inline __m256 dash_cmp(__m256 a, __m256 b) { return (__m256)(__m256i)(OP == _CMP_GT_OQ ? a > b : a < b); }
#define _mm256_cmp_ps(a, b, op) dash_cmp<op>(a, b)
DASH_OP int _mm256_movemask_ps(__m256 v) { __m256i s = (__m256i)v; int m = 0; for (int i = 0; i < 8; i++) m |= (s[i] < 0) << i; return m; }
DASH_OP int _mm256_testz_si256(__m256i a, __m256i b) { __m256i c = a & b; int32_t r = 0; for (int i = 0; i < 8; i++) r |= c[i]; return r == 0; }
DASH_OP __m256i _mm256_castps_si256(__m256 a) { return (__m256i)a; }
DASH_OP __m256i _mm256_cvttps_epi32(__m256 a) { return __builtin_convertvector(a, __m256i); }
DASH_OP __m256 _mm256_cvtepi32_ps(__m256i a) { return __builtin_convertvector(a, __m256); }
DASH_OP dash_simd::Bytes8 dash_load8(const uint8_t* p) { dash_simd::Bytes8 b; std::memcpy(b.v, p, 8); return b; }
#define _mm_loadl_epi64(p) dash_load8((const uint8_t*)(p))
DASH_OP __m256i _mm256_cvtepu8_epi32(dash_simd::Bytes8 b) { __m256i r{}; for (int i = 0; i < 8; i++) r[i] = b.v[i]; return r; }
DASH_OP __m256i _mm256_add_epi32(__m256i a, __m256i b) { return a + b; }
DASH_OP __m256i _mm256_mullo_epi32(__m256i a, __m256i b) { return a * b; }
DASH_OP __m256 dash_gather(const float* b, __m256i i) { return __m256{b[i[0]], b[i[1]], b[i[2]], b[i[3]], b[i[4]], b[i[5]], b[i[6]], b[i[7]]}; }
#define _mm256_i32gather_ps(b, i, s) dash_gather(b, i)
typedef int16_t dash_s8 __attribute__((vector_size(16)));
// Pairs products differently from the real instruction (first half with second half); only the total is used.
DASH_OP __m256i _mm256_madd_epi16(__m256i a, __m256i b) {
  dash_s8 x[2], y[2]; std::memcpy(x, &a, 32); std::memcpy(y, &b, 32);
  return __builtin_convertvector(x[0], __m256i) * __builtin_convertvector(y[0], __m256i) +
         __builtin_convertvector(x[1], __m256i) * __builtin_convertvector(y[1], __m256i); }
DASH_OP __m128 _mm256_castps256_ps128(__m256 v) { return __m128{v[0], v[1], v[2], v[3]}; }
DASH_OP __m128 dash_high(__m256 v) { return __m128{v[4], v[5], v[6], v[7]}; }
#define _mm256_extractf128_ps(v, n) dash_high(v)
DASH_OP __m128 _mm_add_ps(__m128 a, __m128 b) { return a + b; }
DASH_OP __m128 _mm_movehl_ps(__m128 a, __m128 b) { return __m128{b[2], b[3], a[2], a[3]}; }
DASH_OP __m128 _mm_add_ss(__m128 a, __m128 b) { a[0] += b[0]; return a; }
DASH_OP __m128 dash_second(__m128 a) { return __m128{a[1], a[0], a[0], a[0]}; }
#define _mm_shuffle_ps(a, b, n) dash_second(a)
DASH_OP float _mm_cvtss_f32(__m128 a) { return a[0]; }
DASH_OP __m128i _mm256_castsi256_si128(__m256i v) { return __m128i{v[0], v[1], v[2], v[3]}; }
DASH_OP __m128i dash_highi(__m256i v) { return __m128i{v[4], v[5], v[6], v[7]}; }
#define _mm256_extracti128_si256(v, n) dash_highi(v)
DASH_OP __m128i _mm_add_epi32(__m128i a, __m128i b) { return a + b; }
DASH_OP __m128i _mm_hadd_epi32(__m128i a, __m128i b) { return __m128i{a[0] + a[1], a[2] + a[3], b[0] + b[1], b[2] + b[3]}; }
DASH_OP int _mm_cvtsi128_si32(__m128i a) { return a[0]; }
#endif
