// Plain C interface to DASH, so that Python can load it with ctypes and no build tools beyond a C++ compiler.
#include <algorithm>
#include <cstring>
#include "dash.hpp"
using namespace dash;
extern "C" {
Extractor* dash_new(int max_keypoints, float threshold, int upright, int threads, float scale_power, int upsample) {
  auto* e = new Extractor(); e->prm.max_keypoints = max_keypoints; e->prm.threshold = threshold; e->prm.upright = upright;
  e->prm.threads = std::max(1, threads); e->prm.scale_power = scale_power;
  e->prm.upsample = upsample; return e; }
void dash_free(Extractor* e) { delete e; }
int dash_model(Extractor* e, const float* support, int ns, const float* pool, int cells, int cart, float mag_power,
               const float* mean, const float* proj, int out_dim) {
  Model M; M.support.assign(support, support + ns); M.cells = cells; M.cart_cells = cart;
  M.pool.assign(pool, pool + (size_t)cells * P * P); M.mag_power = mag_power; M.out_dim = out_dim; const int R = M.raw_dim();
  M.mean.assign(mean, mean + R); M.proj.assign(proj, proj + (size_t)out_dim * R); M.index_pool(); e->mdl = M; return R; }
void dash_scorer(Extractor* e, const float* w1, const float* b1, const float* w2, int hidden) {
  const size_t C = e->mdl.raw_dim() + 6; e->mdl.s_hidden = hidden; e->mdl.s_w1.assign(w1, w1 + hidden * C);
  e->mdl.s_b1.assign(b1, b1 + hidden); e->mdl.s_w2.assign(w2, w2 + hidden); }
static void put(const std::vector<KeyPoint>& k, float* xy, int* kind) {
  for (size_t i = 0; i < k.size(); i++) { const float v[5] = {k[i].x, k[i].y, k[i].sigma, k[i].angle, k[i].response};
    std::memcpy(xy + 5 * i, v, sizeof v); kind[i] = k[i].kind; } }
// Arrays must hold cap rows. Returns the number of keypoints, or -needed when cap is too small.
int dash_run(Extractor* e, const uint8_t* img, int w, int h, int pool, int cap, float* k, int* kind, int8_t* desc) {
  std::vector<KeyPoint> v; std::vector<int8_t> d;
  if (pool) v = e->detect_describe_scored(img, w, h, w, pool, d); else v = e->detect(img, w, h, w);
  if ((int)v.size() > cap) return -(int)v.size();
  put(v, k, kind); if (pool) std::copy(d.begin(), d.end(), desc); else e->describe_i8(v, desc); return (int)v.size(); }
// Describe given points (x, y, sigma, angle) of an image, without detecting.
void dash_describe(Extractor* e, const uint8_t* img, int w, int h, const float* k, int n, int8_t* desc) {
  std::vector<KeyPoint> v(n); for (int i = 0; i < n; i++) v[i] = {k[4 * i], k[4 * i + 1], k[4 * i + 2], k[4 * i + 3], 1.f, 0};
  e->build_pyramid(img, w, h, w); e->describe_i8(v, desc); }
// Kinds may be null. ia, ib, ratio hold na entries. Returns the number of mutual nearest neighbours.
int dash_match(const int16_t* a, const int* ka, int na, const int16_t* b, const int* kb, int nb, int dim, int threads,
               int* ia, int* ib, float* ratio) {
  std::vector<int> x, y; std::vector<float> r; match(a, ka, na, b, kb, nb, dim, 512.0 * 512.0, std::max(1, threads), x, y, r);
  std::copy(x.begin(), x.end(), ia); std::copy(y.begin(), y.end(), ib); std::copy(r.begin(), r.end(), ratio); return (int)x.size(); }
}
