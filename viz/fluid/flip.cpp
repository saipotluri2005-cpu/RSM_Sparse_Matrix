// flip.cpp -- incompressible Navier-Stokes (FLIP) water in a shaken glass tank.
//
// Every time step:
//   1. particles -> grid (velocities on the faces of a regular hexahedral mesh)
//   2. gravity + the tank's shaking (the solver works in the tank's frame)
//   3. PRESSURE PROJECTION, a mixed finite-element method: velocity in the
//      lowest-order Raviart-Thomas space (one flux per element face), pressure
//      constant per element, lumped face mass. The local face matrices are
//      assembled into COO triplets, converted to CSR (same as sparse_prep.hpp),
//      and the symmetric positive definite Schur complement  S p = B u*  is
//      solved with CG -- on the H200 through gpu_cg when built with USE_GPU,
//      otherwise with a Jacobi-preconditioned CG on the CPU cores.
//   4. grid -> particles (FLIP/PIC blend), particles advected (RK2)
//   5. whitewater: spray, foam and bubbles spawned where the water traps air
//      (vorticity) and at wave crests, then moved by their own rules
// Every frame: the water surface is rebuilt from the particles as a closed mesh
// (surface nets on a smoothed particle density), written with the foam particles
// for render_water_blender.py.
//
//   ./flip nx=160 out=fluid_out seconds=10        (see Params for all options)
//
// Generated with assistance of claude code
#include <omp.h>
#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <random>
#include <string>
#include <vector>

#ifdef USE_GPU
extern "C" {
void *gp_create();
int gp_solve(void *ctx, int n, long long nnz, const int *rp, const int *ci, const double *val,
             const double *b, double *x, double tol, int max_iters, double *solve_ms);
void gp_destroy(void *ctx);
}
#endif

namespace fs = std::filesystem;
static const double G = 9.81;

// ---------------------------------------------------------------------------
// Parameters (key=value on the command line)
// ---------------------------------------------------------------------------
struct Params
{
    int nx = 160;                // cells along the tank; ny, nz follow from the tank shape
    double Lx = 1.2, Ly = 0.75, Lz = 0.4;   // tank inside: length, height, depth (m)
    double depth = 0.25;         // still water depth (m)
    double fps = 30, seconds = 10;
    double shake_amp = 0.06;     // tank displacement amplitude (m)
    double shake_time = 5.0;     // seconds of shaking (smooth start and stop)
    double shake_freq = 0;       // Hz; 0 = first sloshing mode of the tank
    int ppc = 8;                 // particles per cell
    double flip = 0.97;          // FLIP/PIC blend
    double cfl = 2.0;
    double tol = 1e-6;           // CG relative residual
    int max_iters = 3000;
    double mesh_res = 1.5;       // surface mesh cells per simulation cell
    int max_white = 600000;      // whitewater particle cap
    int gpu = 1;                 // use gpu_cg when built with USE_GPU
    std::string out = "fluid_out";
    int ny = 0, nz = 0;
    double h = 0;
};

static Params parse(int argc, char **argv)
{
    Params P;
    for (int a = 1; a < argc; ++a)
    {
        std::string s = argv[a];
        auto eq = s.find('=');
        if (eq == std::string::npos) { std::fprintf(stderr, "ignoring %s (expected key=value)\n", argv[a]); continue; }
        std::string k = s.substr(0, eq), v = s.substr(eq + 1);
        double d = std::atof(v.c_str());
        if (k == "nx") P.nx = (int)d; else if (k == "Lx") P.Lx = d; else if (k == "Ly") P.Ly = d;
        else if (k == "Lz") P.Lz = d; else if (k == "depth") P.depth = d; else if (k == "fps") P.fps = d;
        else if (k == "seconds") P.seconds = d; else if (k == "shake_amp") P.shake_amp = d;
        else if (k == "shake_time") P.shake_time = d; else if (k == "shake_freq") P.shake_freq = d;
        else if (k == "ppc") P.ppc = (int)d; else if (k == "flip") P.flip = d; else if (k == "cfl") P.cfl = d;
        else if (k == "tol") P.tol = d; else if (k == "max_iters") P.max_iters = (int)d;
        else if (k == "mesh_res") P.mesh_res = d; else if (k == "max_white") P.max_white = (int)d;
        else if (k == "gpu") P.gpu = (int)d; else if (k == "out") P.out = v;
        else std::fprintf(stderr, "unknown option %s\n", k.c_str());
    }
    P.h = P.Lx / P.nx;
    P.ny = std::max(4, (int)std::lround(P.Ly / P.h));
    P.nz = std::max(4, (int)std::lround(P.Lz / P.h));
    P.Ly = P.ny * P.h;
    P.Lz = P.nz * P.h;
    if (P.shake_freq <= 0)
    {
        const double k = M_PI / P.Lx;   // first sloshing mode along the tank
        P.shake_freq = std::sqrt(G * k * std::tanh(k * P.depth)) / (2 * M_PI);
    }
    return P;
}

// tank displacement X(t) = A sin(wt) sin^2(pi t / T) on [0, T]: starts and stops smoothly
static double tank_x(const Params &P, double t)
{
    if (t <= 0 || t >= P.shake_time) return 0.0;
    const double s = std::sin(M_PI * t / P.shake_time);
    return P.shake_amp * std::sin(2 * M_PI * P.shake_freq * t) * s * s;
}
static double tank_acc(const Params &P, double t)
{
    const double e = 1e-4;
    return (tank_x(P, t + e) - 2 * tank_x(P, t) + tank_x(P, t - e)) / (e * e);
}

// ---------------------------------------------------------------------------
// Staggered (MAC) velocity component: values on one family of element faces
// ---------------------------------------------------------------------------
struct Comp
{
    int sx, sy, sz;          // samples per axis
    float ox, oy, oz;        // sample offset in cells (face centre)
    std::vector<float> d, old, wsum;
    std::vector<uint8_t> valid;
    void init(int a, int b, int c, float x, float y, float z)
    {
        sx = a; sy = b; sz = c; ox = x; oy = y; oz = z;
        size_t n = (size_t)a * b * c;
        d.assign(n, 0); old.assign(n, 0); wsum.assign(n, 0); valid.assign(n, 0);
    }
    size_t id(int i, int j, int k) const { return i + (size_t)sx * (j + (size_t)sy * k); }
};

// trilinear stencil of a point in a component's sample lattice
struct Stencil { size_t idx[8]; float w[8]; };
static inline Stencil stencil(const Comp &c, double h, double x, double y, double z)
{
    double gx = x / h - c.ox, gy = y / h - c.oy, gz = z / h - c.oz;
    int i = std::clamp((int)std::floor(gx), 0, c.sx - 2);
    int j = std::clamp((int)std::floor(gy), 0, c.sy - 2);
    int k = std::clamp((int)std::floor(gz), 0, c.sz - 2);
    float fx = (float)std::clamp(gx - i, 0.0, 1.0), fy = (float)std::clamp(gy - j, 0.0, 1.0),
          fz = (float)std::clamp(gz - k, 0.0, 1.0);
    Stencil s;
    for (int q = 0; q < 8; ++q)
    {
        const int a = q & 1, b = (q >> 1) & 1, e = (q >> 2) & 1;
        s.idx[q] = c.id(i + a, j + b, k + e);
        s.w[q] = (a ? fx : 1 - fx) * (b ? fy : 1 - fy) * (e ? fz : 1 - fz);
    }
    return s;
}
static inline float sample(const Comp &c, const std::vector<float> &f, double h, double x, double y, double z)
{
    Stencil s = stencil(c, h, x, y, z);
    float v = 0;
    for (int q = 0; q < 8; ++q) v += s.w[q] * f[s.idx[q]];
    return v;
}

// fill invalid samples from valid neighbours, `layers` rings deep
static void extrapolate(Comp &c, int layers)
{
    std::vector<uint8_t> nv;
    std::vector<float> nd;
    for (int L = 0; L < layers; ++L)
    {
        nv = c.valid; nd = c.d;
#pragma omp parallel for collapse(2) schedule(static)
        for (int k = 0; k < c.sz; ++k)
            for (int j = 0; j < c.sy; ++j)
                for (int i = 0; i < c.sx; ++i)
                {
                    size_t p = c.id(i, j, k);
                    if (c.valid[p]) continue;
                    float s = 0; int n = 0;
                    if (i > 0 && c.valid[p - 1]) { s += c.d[p - 1]; ++n; }
                    if (i < c.sx - 1 && c.valid[p + 1]) { s += c.d[p + 1]; ++n; }
                    if (j > 0 && c.valid[p - c.sx]) { s += c.d[p - c.sx]; ++n; }
                    if (j < c.sy - 1 && c.valid[p + c.sx]) { s += c.d[p + c.sx]; ++n; }
                    size_t pl = (size_t)c.sx * c.sy;
                    if (k > 0 && c.valid[p - pl]) { s += c.d[p - pl]; ++n; }
                    if (k < c.sz - 1 && c.valid[p + pl]) { s += c.d[p + pl]; ++n; }
                    if (n) { nd[p] = s / n; nv[p] = 1; }
                }
        c.valid.swap(nv); c.d.swap(nd);
    }
}

// ---------------------------------------------------------------------------
// The simulation state
// ---------------------------------------------------------------------------
struct Particles { std::vector<float> x, y, z, u, v, w; size_t n() const { return x.size(); } };
struct White { float x, y, z, u, v, w, life, maxlife; uint8_t type; };   // 0 spray, 1 foam, 2 bubble

struct Sim
{
    Params P;
    int nx, ny, nz;
    double h;
    Comp U, V, W;
    std::vector<uint8_t> fluid;        // per element (cell)
    std::vector<int> count;            // particles per cell
    Particles p;
    std::vector<White> white;
    std::mt19937 rng{12345};
    // per-frame statistics
    long long frame_iters = 0;
    double frame_solve_ms = 0, frame_assemble_ms = 0;
    int last_unknowns = 0;
    long long last_nnz = 0;
    void *gpu = nullptr;

    size_t cid(int i, int j, int k) const { return i + (size_t)nx * (j + (size_t)ny * k); }

    explicit Sim(const Params &prm) : P(prm), nx(prm.nx), ny(prm.ny), nz(prm.nz), h(prm.h)
    {
        U.init(nx + 1, ny, nz, 0.0f, 0.5f, 0.5f);
        V.init(nx, ny + 1, nz, 0.5f, 0.0f, 0.5f);
        W.init(nx, ny, nz + 1, 0.5f, 0.5f, 0.0f);
        fluid.assign((size_t)nx * ny * nz, 0);
        count.assign((size_t)nx * ny * nz, 0);
        // seed ppc particles per cell below the still-water depth, jittered in sub-cells
        const int sub = std::max(1, (int)std::lround(std::cbrt((double)P.ppc)));
        std::uniform_real_distribution<float> U01(0.f, 1.f);
        const int jmax = (int)std::lround(P.depth / h);
        for (int k = 0; k < nz; ++k)
            for (int j = 0; j < jmax; ++j)
                for (int i = 0; i < nx; ++i)
                    for (int a = 0; a < sub; ++a)
                        for (int b = 0; b < sub; ++b)
                            for (int c = 0; c < sub; ++c)
                            {
                                p.x.push_back((float)((i + (a + U01(rng)) / sub) * h));
                                p.y.push_back((float)((j + (b + U01(rng)) / sub) * h));
                                p.z.push_back((float)((k + (c + U01(rng)) / sub) * h));
                                p.u.push_back(0); p.v.push_back(0); p.w.push_back(0);
                            }
#ifdef USE_GPU
        if (P.gpu) gpu = gp_create();
#endif
    }
    ~Sim()
    {
#ifdef USE_GPU
        if (gpu) gp_destroy(gpu);
#endif
    }

    int cell_of(float x, double L, int n) const { return std::clamp((int)(x / h), 0, n - 1); (void)L; }

    // -------------------------------------------------------------- particles -> grid
    void to_grid()
    {
        std::fill(count.begin(), count.end(), 0);
        for (Comp *c : {&U, &V, &W})
        {
            std::fill(c->d.begin(), c->d.end(), 0.f);
            std::fill(c->wsum.begin(), c->wsum.end(), 0.f);
        }
        const size_t n = p.n();
#pragma omp parallel for schedule(static)
        for (size_t q = 0; q < n; ++q)
        {
            const double x = p.x[q], y = p.y[q], z = p.z[q];
            const size_t c = cid(cell_of(p.x[q], P.Lx, nx), cell_of(p.y[q], P.Ly, ny), cell_of(p.z[q], P.Lz, nz));
#pragma omp atomic
            count[c] += 1;
            const float vel[3] = {p.u[q], p.v[q], p.w[q]};
            Comp *cs[3] = {&U, &V, &W};
            for (int a = 0; a < 3; ++a)
            {
                Stencil s = stencil(*cs[a], h, x, y, z);
                for (int t = 0; t < 8; ++t)
                {
#pragma omp atomic
                    cs[a]->d[s.idx[t]] += s.w[t] * vel[a];
#pragma omp atomic
                    cs[a]->wsum[s.idx[t]] += s.w[t];
                }
            }
        }
#pragma omp parallel for schedule(static)
        for (size_t c = 0; c < fluid.size(); ++c) fluid[c] = count[c] > 0;
        for (Comp *c : {&U, &V, &W})
        {
#pragma omp parallel for schedule(static)
            for (size_t i = 0; i < c->d.size(); ++i)
            {
                c->valid[i] = c->wsum[i] > 1e-6f;
                c->d[i] = c->valid[i] ? c->d[i] / c->wsum[i] : 0.f;
            }
            extrapolate(*c, 3);
            c->old = c->d;
        }
    }

    void forces(double dt, double t)
    {
        const float dv = (float)(-G * dt), du = (float)(-tank_acc(P, t) * dt);
#pragma omp parallel for schedule(static)
        for (size_t i = 0; i < V.d.size(); ++i) V.d[i] += dv;
#pragma omp parallel for schedule(static)
        for (size_t i = 0; i < U.d.size(); ++i) U.d[i] += du;
        walls();
    }
    void walls()
    {
        for (int k = 0; k < nz; ++k) for (int j = 0; j < ny; ++j) { U.d[U.id(0, j, k)] = 0; U.d[U.id(nx, j, k)] = 0; }
        for (int k = 0; k < nz; ++k) for (int i = 0; i < nx; ++i) { V.d[V.id(i, 0, k)] = 0; V.d[V.id(i, ny, k)] = 0; }
        for (int j = 0; j < ny; ++j) for (int i = 0; i < nx; ++i) { W.d[W.id(i, j, 0)] = 0; W.d[W.id(i, j, nz)] = 0; }
    }

    // -------------------------------------------------------------- mixed FEM projection
    // Unknowns: one pressure per fluid element (Q0). Velocity: one normal flux per
    // element face (RT0). For an interior face f between elements a (minus side) and
    // b (plus side) the local divergence operator is B_f = h^2 [+1 (a), -1 (b)] and
    // the lumped face mass is m_f = rho h^3 (half from each element). Eliminating the
    // velocity gives the Schur complement S = sum_f dt/(rho m_f) B_f^T B_f, assembled
    // here face by face. Air elements carry p = 0 (free surface), wall faces carry
    // u = 0 (no flux), so they drop out. Scaled by rho/(dt h), S is the integer matrix
    // with the number of non-wall neighbours on the diagonal and -1 to each fluid
    // neighbour; the solve is for P = dt p / (rho h^2)... see `project`.
    std::vector<int> map_;
    std::vector<int> cr, cc;     // COO
    std::vector<double> cv, rhs, pres;
    std::vector<int> rp, ci;     // CSR
    std::vector<double> val;

    void add(int r, int c, double v) { cr.push_back(r); cc.push_back(c); cv.push_back(v); }

    void project(double dt)
    {
        auto t0 = std::chrono::steady_clock::now();
        const size_t nc = fluid.size();
        map_.assign(nc, -1);
        int N = 0;
        for (size_t c = 0; c < nc; ++c) if (fluid[c]) map_[c] = N++;
        last_unknowns = N;
        if (N == 0) return;
        cr.clear(); cc.clear(); cv.clear();
        rhs.assign(N, 0.0);
        // face "elements": local 2x2 Schur blocks and the local divergence of u*
        auto face = [&](size_t a, size_t b, float uf) {
            const int ia = map_[a], ib = map_[b];
            if (ia < 0 && ib < 0) return;
            if (ia >= 0) { add(ia, ia, 1.0); rhs[ia] -= h * uf; }
            if (ib >= 0) { add(ib, ib, 1.0); rhs[ib] += h * uf; }
            if (ia >= 0 && ib >= 0) { add(ia, ib, -1.0); add(ib, ia, -1.0); }
        };
        for (int k = 0; k < nz; ++k)
            for (int j = 0; j < ny; ++j)
                for (int i = 1; i < nx; ++i) face(cid(i - 1, j, k), cid(i, j, k), U.d[U.id(i, j, k)]);
        for (int k = 0; k < nz; ++k)
            for (int j = 1; j < ny; ++j)
                for (int i = 0; i < nx; ++i) face(cid(i, j - 1, k), cid(i, j, k), V.d[V.id(i, j, k)]);
        for (int k = 1; k < nz; ++k)
            for (int j = 0; j < ny; ++j)
                for (int i = 0; i < nx; ++i) face(cid(i, j, k - 1), cid(i, j, k), W.d[W.id(i, j, k)]);
        // volume correction: FLIP particles slowly bunch up; cells holding more particles than
        // they started with are given a small target expansion, which spreads them back out
        // (interior cells only, density averaged over the 3x3x3 neighbourhood to ignore noise;
        // both signs, so the total volume is pulled back toward its starting value)
#pragma omp parallel for collapse(2) schedule(static)
        for (int k = 1; k < nz - 1; ++k)
            for (int j = 1; j < ny - 1; ++j)
                for (int i = 1; i < nx - 1; ++i)
                {
                    const size_t c = cid(i, j, k);
                    if (map_[c] < 0) continue;
                    int sum = 0, full = 0;
                    for (int dc = -1; dc <= 1; ++dc) for (int db = -1; db <= 1; ++db) for (int da = -1; da <= 1; ++da)
                    {
                        const size_t n = cid(i + da, j + db, k + dc);
                        sum += count[n]; full += fluid[n];
                    }
                    if (full < 27) continue;
                    const double dev = std::clamp(sum / (27.0 * P.ppc) - 1.0, -0.5, 0.5);
                    rhs[map_[c]] += h * h * 0.05 * dev / dt;
                }
        // COO -> CSR: count, scatter, sort each row, merge duplicates
        std::vector<int> cnt(N + 1, 0);
        for (int r : cr) cnt[r + 1]++;
        for (int r = 0; r < N; ++r) cnt[r + 1] += cnt[r];
        std::vector<int> pos(cnt.begin(), cnt.end() - 1), sc(cr.size());
        std::vector<double> sv(cr.size());
        for (size_t e = 0; e < cr.size(); ++e) { int q = pos[cr[e]]++; sc[q] = cc[e]; sv[q] = cv[e]; }
        rp.assign(N + 1, 0); ci.clear(); val.clear();
        ci.reserve(7 * (size_t)N); val.reserve(7 * (size_t)N);
        for (int r = 0; r < N; ++r)
        {
            // rows hold at most 6 faces' worth of entries: insertion sort by column
            for (int a = cnt[r] + 1; a < cnt[r + 1]; ++a)
                for (int b = a; b > cnt[r] && sc[b - 1] > sc[b]; --b) { std::swap(sc[b - 1], sc[b]); std::swap(sv[b - 1], sv[b]); }
            for (int a = cnt[r]; a < cnt[r + 1]; ++a)
            {
                if ((int)ci.size() > rp[r] && ci.back() == sc[a]) val.back() += sv[a];
                else { ci.push_back(sc[a]); val.push_back(sv[a]); }
            }
            rp[r + 1] = (int)ci.size();
        }
        last_nnz = (long long)ci.size();
        frame_assemble_ms += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();

        pres.assign(N, 0.0);
        int its = 0;
        double ms = 0;
#ifdef USE_GPU
        if (gpu) its = gp_solve(gpu, N, last_nnz, rp.data(), ci.data(), val.data(), rhs.data(), pres.data(), P.tol, P.max_iters, &ms);
        else
#endif
            its = cpu_pcg(N, ms);
        frame_iters += its;
        frame_solve_ms += ms;

        // velocity update on every face touching fluid: u_f -= (P_b - P_a) / h
        auto upd = [&](Comp &c, size_t f, size_t a, size_t b) {
            const int ia = map_[a], ib = map_[b];
            if (ia < 0 && ib < 0) { c.valid[f] = 0; return; }
            const double pa = ia >= 0 ? pres[ia] : 0.0, pb = ib >= 0 ? pres[ib] : 0.0;
            c.d[f] -= (float)((pb - pa) / h);
            c.valid[f] = 1;
        };
        for (Comp *c : {&U, &V, &W}) std::fill(c->valid.begin(), c->valid.end(), 0);
#pragma omp parallel for collapse(2) schedule(static)
        for (int k = 0; k < nz; ++k)
            for (int j = 0; j < ny; ++j)
            {
                for (int i = 1; i < nx; ++i) upd(U, U.id(i, j, k), cid(i - 1, j, k), cid(i, j, k));
                if (j > 0) for (int i = 0; i < nx; ++i) upd(V, V.id(i, j, k), cid(i, j - 1, k), cid(i, j, k));
                if (k > 0) for (int i = 0; i < nx; ++i) upd(W, W.id(i, j, k), cid(i, j, k - 1), cid(i, j, k));
            }
        // wall faces are exact (zero flux): valid
        for (int k = 0; k < nz; ++k) for (int j = 0; j < ny; ++j) { U.valid[U.id(0, j, k)] = U.valid[U.id(nx, j, k)] = 1; }
        for (int k = 0; k < nz; ++k) for (int i = 0; i < nx; ++i) { V.valid[V.id(i, 0, k)] = V.valid[V.id(i, ny, k)] = 1; }
        for (int j = 0; j < ny; ++j) for (int i = 0; i < nx; ++i) { W.valid[W.id(i, j, 0)] = W.valid[W.id(i, j, nz)] = 1; }
        for (Comp *c : {&U, &V, &W}) extrapolate(*c, 4);
        walls();
    }

    // Jacobi-preconditioned CG on the CPU cores (same stopping test as gpu_cg)
    int cpu_pcg(int N, double &ms)
    {
        auto t0 = std::chrono::steady_clock::now();
        std::vector<double> r(rhs), z(N), q(N), Aq(N), dinv(N);
        for (int i = 0; i < N; ++i)
            for (int a = rp[i]; a < rp[i + 1]; ++a) if (ci[a] == i) dinv[i] = 1.0 / val[a];
        double bb = 0, rz = 0;
#pragma omp parallel for reduction(+ : bb, rz)
        for (int i = 0; i < N; ++i) { z[i] = dinv[i] * r[i]; q[i] = z[i]; bb += r[i] * r[i]; rz += r[i] * z[i]; }
        const double bn = std::sqrt(bb);
        int it = 0;
        if (bn > 0)
            for (it = 1; it <= P.max_iters; ++it)
            {
                double qAq = 0;
#pragma omp parallel for reduction(+ : qAq)
                for (int i = 0; i < N; ++i)
                {
                    double s = 0;
                    for (int a = rp[i]; a < rp[i + 1]; ++a) s += val[a] * q[ci[a]];
                    Aq[i] = s; qAq += q[i] * s;
                }
                const double al = rz / qAq;
                double rr = 0, rzn = 0;
#pragma omp parallel for reduction(+ : rr, rzn)
                for (int i = 0; i < N; ++i)
                {
                    pres[i] += al * q[i]; r[i] -= al * Aq[i]; z[i] = dinv[i] * r[i];
                    rr += r[i] * r[i]; rzn += r[i] * z[i];
                }
                if (std::sqrt(rr) / bn < P.tol || !std::isfinite(rr)) break;
                const double be = rzn / rz; rz = rzn;
#pragma omp parallel for
                for (int i = 0; i < N; ++i) q[i] = z[i] + be * q[i];
            }
        ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
        return it;
    }

    double max_divergence() const
    {
        double m = 0;
        for (int k = 0; k < nz; ++k)
            for (int j = 0; j < ny; ++j)
                for (int i = 0; i < nx; ++i)
                    if (fluid[cid(i, j, k)])
                    {
                        double d = U.d[U.id(i + 1, j, k)] - U.d[U.id(i, j, k)] + V.d[V.id(i, j + 1, k)] - V.d[V.id(i, j, k)] +
                                   W.d[W.id(i, j, k + 1)] - W.d[W.id(i, j, k)];
                        m = std::max(m, std::fabs(d) / h);
                    }
        return m;
    }

    // -------------------------------------------------------------- grid -> particles, advect
    void vel(double x, double y, double z, float &u, float &v, float &w) const
    {
        u = sample(U, U.d, h, x, y, z); v = sample(V, V.d, h, x, y, z); w = sample(W, W.d, h, x, y, z);
    }
    void to_particles_and_advect(double dt)
    {
        const size_t n = p.n();
        const float fl = (float)P.flip;
        const float lo = (float)(1e-3 * h);
        const float hi[3] = {(float)(P.Lx - 1e-3 * h), (float)(P.Ly - 1e-3 * h), (float)(P.Lz - 1e-3 * h)};
#pragma omp parallel for schedule(static)
        for (size_t q = 0; q < n; ++q)
        {
            const double x = p.x[q], y = p.y[q], z = p.z[q];
            float pu, pv, pw;
            vel(x, y, z, pu, pv, pw);
            auto delta = [&](const Comp &c) {
                Stencil s = stencil(c, h, x, y, z);
                float d = 0;
                for (int t = 0; t < 8; ++t) d += s.w[t] * (c.d[s.idx[t]] - c.old[s.idx[t]]);
                return d;
            };
            p.u[q] = (1 - fl) * pu + fl * (p.u[q] + delta(U));
            p.v[q] = (1 - fl) * pv + fl * (p.v[q] + delta(V));
            p.w[q] = (1 - fl) * pw + fl * (p.w[q] + delta(W));
            // RK2 through the divergence-free grid velocity
            float mu, mv, mw;
            vel(x + 0.5 * dt * pu, y + 0.5 * dt * pv, z + 0.5 * dt * pw, mu, mv, mw);
            float X[3] = {(float)(x + dt * mu), (float)(y + dt * mv), (float)(z + dt * mw)};
            float *V3[3] = {&p.u[q], &p.v[q], &p.w[q]};
            for (int a = 0; a < 3; ++a)
                if (X[a] < lo || X[a] > hi[a]) { X[a] = std::clamp(X[a], lo, hi[a]); *V3[a] = 0; }
            p.x[q] = X[0]; p.y[q] = X[1]; p.z[q] = X[2];
        }
    }

    // -------------------------------------------------------------- whitewater
    int fluid_around(int i, int j, int k) const
    {
        int n = 0;
        for (int c = -1; c <= 1; ++c) for (int b = -1; b <= 1; ++b) for (int a = -1; a <= 1; ++a)
        {
            int I = i + a, J = j + b, K = k + c;
            if (I < 0 || J < 0 || K < 0 || I >= nx || J >= ny || K >= nz) { ++n; continue; }   // walls count as full
            n += fluid[cid(I, J, K)];
        }
        return n;
    }
    void whitewater(double dt, double t)
    {
        auto phi = [](double v, double lo, double hi) { return std::clamp((v - lo) / (hi - lo), 0.0, 1.0); };
        const int T = omp_get_max_threads();
        std::vector<std::vector<White>> born(T);
        const size_t n = p.n();
        const double room = std::max(0, P.max_white - (int)white.size());
#pragma omp parallel
        {
            std::mt19937 r(1234567u + 7919u * omp_get_thread_num() + (unsigned)(t * 1e4));
            std::uniform_real_distribution<double> U01(0, 1);
            auto &mine = born[omp_get_thread_num()];
#pragma omp for schedule(static)
            for (size_t q = 0; q < n; ++q)
            {
                const int i = std::min(nx - 1, (int)(p.x[q] / h)), j = std::min(ny - 1, (int)(p.y[q] / h)),
                          k = std::min(nz - 1, (int)(p.z[q] / h));
                const int around = fluid_around(i, j, k);
                if (around >= 27 || room <= 0) continue;            // only near the surface
                const double sp2 = p.u[q] * p.u[q] + p.v[q] * p.v[q] + p.w[q] * p.w[q];
                const double ke = phi(0.5 * sp2, 0.15, 1.0);
                if (ke <= 0) continue;
                // trapped air ~ vorticity magnitude (central differences of grid velocity)
                const double x = p.x[q], y = p.y[q], z = p.z[q], e = h;
                float a1, a2, a3, b1, b2, b3;
                vel(x, y + e, z, a1, a2, a3); vel(x, y - e, z, b1, b2, b3);
                const double du_dy = (a1 - b1) / (2 * e), dw_dy = (a3 - b3) / (2 * e);
                vel(x, y, z + e, a1, a2, a3); vel(x, y, z - e, b1, b2, b3);
                const double du_dz = (a1 - b1) / (2 * e), dv_dz = (a2 - b2) / (2 * e);
                vel(x + e, y, z, a1, a2, a3); vel(x - e, y, z, b1, b2, b3);
                const double dv_dx = (a2 - b2) / (2 * e), dw_dx = (a3 - b3) / (2 * e);
                const double vort = std::sqrt((dw_dy - dv_dz) * (dw_dy - dv_dz) + (du_dz - dw_dx) * (du_dz - dw_dx) +
                                              (dv_dx - du_dy) * (dv_dx - du_dy));
                const double ta = phi(vort, 6.0, 30.0);
                // wave crest: moving out of the water (normal = away from the fluid)
                double nxv = 0, nyv = 0, nzv = 0;
                auto f = [&](int I, int J, int K) {
                    if (I < 0 || J < 0 || K < 0 || I >= nx || J >= ny || K >= nz) return 1.0;
                    return (double)fluid[cid(I, J, K)];
                };
                nxv = f(i - 1, j, k) - f(i + 1, j, k); nyv = f(i, j - 1, k) - f(i, j + 1, k); nzv = f(i, j, k - 1) - f(i, j, k + 1);
                const double nl = std::sqrt(nxv * nxv + nyv * nyv + nzv * nzv);
                double wc = 0;
                if (nl > 0) wc = phi((p.u[q] * nxv + p.v[q] * nyv + p.w[q] * nzv) / nl, 0.5, 2.0);
                const double rate = (12.0 * ta + 20.0 * wc) * ke;         // new particles per second per surface particle
                double expect = rate * dt;
                while (expect > 0)
                {
                    if (U01(r) < std::min(1.0, expect))
                    {
                        White wp;
                        wp.x = (float)(x + (U01(r) - 0.5) * h); wp.y = (float)(y + (U01(r) - 0.5) * h); wp.z = (float)(z + (U01(r) - 0.5) * h);
                        wp.u = p.u[q]; wp.v = p.v[q]; wp.w = p.w[q];
                        wp.maxlife = wp.life = (float)(0.8 + 2.2 * U01(r));
                        wp.type = 0;
                        mine.push_back(wp);
                    }
                    expect -= 1.0;
                }
            }
        }
        for (auto &b : born)
            for (auto &w : b) { if ((int)white.size() >= P.max_white) break; white.push_back(w); }

        const float ax = (float)(-tank_acc(P, t));
#pragma omp parallel for schedule(static)
        for (size_t q = 0; q < white.size(); ++q)
        {
            White &w = white[q];
            const int i = std::clamp((int)(w.x / h), 0, nx - 1), j = std::clamp((int)(w.y / h), 0, ny - 1),
                      k = std::clamp((int)(w.z / h), 0, nz - 1);
            const int around = fluid_around(i, j, k);
            float fu, fv, fw;
            vel(w.x, w.y, w.z, fu, fv, fw);
            if (around < 6)        // spray: ballistic, light air drag
            {
                w.type = 0;
                w.u += (float)dt * (ax - 0.5f * w.u); w.v += (float)dt * (-(float)G - 0.5f * w.v); w.w += (float)dt * (-0.5f * w.w);
                w.life -= 0.4f * (float)dt;
            }
            else if (around < 24 || !fluid[cid(i, j, k)])   // foam: rides the surface
            {
                w.type = 1;
                w.u = fu; w.v = fv; w.w = fw;
                w.life -= (float)dt;
            }
            else                   // bubble: buoyant, dragged by the water
            {
                w.type = 2;
                w.u += 0.6f * (fu - w.u); w.v += 0.6f * (fv - w.v) + (float)(2.5 * G * dt); w.w += 0.6f * (fw - w.w);
                w.life -= 0.3f * (float)dt;
            }
            w.x += (float)dt * w.u; w.y += (float)dt * w.v; w.z += (float)dt * w.w;
            w.x = std::clamp(w.x, 0.f, (float)P.Lx); w.y = std::clamp(w.y, 0.f, (float)P.Ly); w.z = std::clamp(w.z, 0.f, (float)P.Lz);
        }
        // spray that reaches the open top of the tank leaves the scene
        const float top = (float)(P.Ly - h);
        white.erase(std::remove_if(white.begin(), white.end(), [top](const White &w) { return w.life <= 0 || w.y >= top; }), white.end());
    }

    double max_speed() const
    {
        double m = 0;
#pragma omp parallel for reduction(max : m)
        for (size_t q = 0; q < p.n(); ++q) m = std::max(m, (double)(p.u[q] * p.u[q] + p.v[q] * p.v[q] + p.w[q] * p.w[q]));
        return std::sqrt(m);
    }

    void step(double dt, double t)
    {
        to_grid();
        forces(dt, t);
        project(dt);
        to_particles_and_advect(dt);
        whitewater(dt, t);
    }
};

// ---------------------------------------------------------------------------
// Surface: smoothed particle density on a finer node grid, iso-surface by surface
// nets (one vertex per cut cell, one quad per cut edge), closed at the tank walls.
// ---------------------------------------------------------------------------
struct Mesh { std::vector<float> v; std::vector<int> q; double volume = 0; };

static Mesh surface(const Sim &S)
{
    const Params &P = S.P;
    const double hf = P.h / P.mesh_res;
    const int Nx = (int)std::ceil(P.Lx / hf) + 3, Ny = (int)std::ceil(P.Ly / hf) + 3, Nz = (int)std::ceil(P.Lz / hf) + 3;
    auto node = [&](int i, int j, int k) { return i + (size_t)Nx * (j + (size_t)Ny * k); };
    auto pos = [&](int i) { return (i - 1) * hf; };                // node i sits at (i-1) hf: one padding node outside
    std::vector<float> F((size_t)Nx * Ny * Nz, 0.f);
    const double rad = 1.25 * P.h, r2 = rad * rad;
    const int reach = (int)std::ceil(rad / hf);
    const size_t n = S.p.n();
#pragma omp parallel for schedule(dynamic, 4096)
    for (size_t q = 0; q < n; ++q)
    {
        // mirror images across nearby walls, so the density does not drop at the glass
        const double L[3] = {P.Lx, P.Ly, P.Lz}, X0[3] = {S.p.x[q], S.p.y[q], S.p.z[q]};
        double img[3][3];
        int nimg[3];
        for (int a = 0; a < 3; ++a)
        {
            nimg[a] = 0;
            img[a][nimg[a]++] = X0[a];
            if (X0[a] < rad) img[a][nimg[a]++] = -X0[a];
            if (X0[a] > L[a] - rad) img[a][nimg[a]++] = 2 * L[a] - X0[a];
        }
        for (int ia = 0; ia < nimg[0]; ++ia)
            for (int ib = 0; ib < nimg[1]; ++ib)
                for (int ic = 0; ic < nimg[2]; ++ic)
                {
                    const double x = img[0][ia], y = img[1][ib], z = img[2][ic];
                    const int ci = (int)std::lround(x / hf) + 1, cj = (int)std::lround(y / hf) + 1, ck = (int)std::lround(z / hf) + 1;
                    for (int k = std::max(1, ck - reach); k <= std::min(Nz - 2, ck + reach); ++k)
                        for (int j = std::max(1, cj - reach); j <= std::min(Ny - 2, cj + reach); ++j)
                            for (int i = std::max(1, ci - reach); i <= std::min(Nx - 2, ci + reach); ++i)
                            {
                                const double dx = pos(i) - x, dy = pos(j) - y, dz = pos(k) - z, d2 = dx * dx + dy * dy + dz * dz;
                                if (d2 >= r2) continue;
                                const double s = 1 - d2 / r2;
#pragma omp atomic
                                F[node(i, j, k)] += (float)(s * s * s);
                            }
                }
    }
    // one [1 2 1]/4 smoothing pass along each axis
    for (int ax = 0; ax < 3; ++ax)
    {
        std::vector<float> G2(F);
        const size_t st = ax == 0 ? 1 : ax == 1 ? (size_t)Nx : (size_t)Nx * Ny;
        const int len = ax == 0 ? Nx : ax == 1 ? Ny : Nz;
#pragma omp parallel for collapse(2)
        for (int k = 0; k < Nz; ++k)
            for (int j = 0; j < Ny; ++j)
                for (int i = 0; i < Nx; ++i)
                {
                    const int c = ax == 0 ? i : ax == 1 ? j : k;
                    if (c == 0 || c == len - 1) continue;
                    const size_t p = node(i, j, k);
                    G2[p] = 0.25f * F[p - st] + 0.5f * F[p] + 0.25f * F[p + st];
                }
        F.swap(G2);
    }
    // keep the padding ring empty so the surface closes just at the walls
    for (int k = 0; k < Nz; ++k) for (int j = 0; j < Ny; ++j) for (int i = 0; i < Nx; ++i)
        if (i == 0 || j == 0 || k == 0 || i == Nx - 1 || j == Ny - 1 || k == Nz - 1) F[node(i, j, k)] = 0;
    // interior density of evenly spread particles; the surface is at half of it
    const double Fint = (P.ppc / (P.h * P.h * P.h)) * 4 * M_PI * rad * rad * rad * (16.0 / 315.0);
    const float iso = (float)(0.5 * Fint);

    Mesh M;
    std::vector<int> vid((size_t)(Nx - 1) * (Ny - 1) * (Nz - 1), -1);
    auto cell = [&](int i, int j, int k) { return i + (size_t)(Nx - 1) * (j + (size_t)(Ny - 1) * k); };
    static const int E[12][2] = {{0, 1}, {2, 3}, {4, 5}, {6, 7}, {0, 2}, {1, 3}, {4, 6}, {5, 7}, {0, 4}, {1, 5}, {2, 6}, {3, 7}};
    for (int k = 0; k < Nz - 1; ++k)
        for (int j = 0; j < Ny - 1; ++j)
            for (int i = 0; i < Nx - 1; ++i)
            {
                float c[8];
                int in = 0;
                for (int q = 0; q < 8; ++q) { c[q] = F[node(i + (q & 1), j + ((q >> 1) & 1), k + ((q >> 2) & 1))] - iso; in += c[q] > 0; }
                if (in == 0 || in == 8) continue;
                double sx = 0, sy = 0, sz = 0; int ne = 0;
                for (auto &e : E)
                {
                    const float a = c[e[0]], b = c[e[1]];
                    if ((a > 0) == (b > 0)) continue;
                    const double t = a / (a - b);
                    const int qa = e[0], qb = e[1];
                    sx += (qa & 1) + t * ((qb & 1) - (qa & 1));
                    sy += ((qa >> 1) & 1) + t * (((qb >> 1) & 1) - ((qa >> 1) & 1));
                    sz += ((qa >> 2) & 1) + t * (((qb >> 2) & 1) - ((qa >> 2) & 1));
                    ++ne;
                }
                double X = pos(i) + hf * sx / ne, Y = pos(j) + hf * sy / ne, Z = pos(k) + hf * sz / ne;
                X = std::clamp(X, 0.0, P.Lx); Y = std::clamp(Y, 0.0, P.Ly); Z = std::clamp(Z, 0.0, P.Lz);   // touch the glass, never cross it
                vid[cell(i, j, k)] = (int)(M.v.size() / 3);
                M.v.push_back((float)X); M.v.push_back((float)Y); M.v.push_back((float)Z);
            }
    // one quad per edge that crosses the surface, oriented so the normal points out of the water
    auto quad = [&](int a, int b, int c, int d, bool flip) {
        if (a < 0 || b < 0 || c < 0 || d < 0) return;
        if (flip) std::swap(b, d);
        M.q.push_back(a); M.q.push_back(b); M.q.push_back(c); M.q.push_back(d);
    };
    for (int k = 1; k < Nz - 1; ++k)
        for (int j = 1; j < Ny - 1; ++j)
            for (int i = 0; i < Nx - 1; ++i)    // x edges
            {
                const bool a = F[node(i, j, k)] > iso, b = F[node(i + 1, j, k)] > iso;
                if (a == b) continue;
                quad(vid[cell(i, j - 1, k - 1)], vid[cell(i, j, k - 1)], vid[cell(i, j, k)], vid[cell(i, j - 1, k)], !a);
            }
    for (int k = 1; k < Nz - 1; ++k)
        for (int j = 0; j < Ny - 1; ++j)
            for (int i = 1; i < Nx - 1; ++i)    // y edges
            {
                const bool a = F[node(i, j, k)] > iso, b = F[node(i, j + 1, k)] > iso;
                if (a == b) continue;
                quad(vid[cell(i - 1, j, k - 1)], vid[cell(i - 1, j, k)], vid[cell(i, j, k)], vid[cell(i, j, k - 1)], !a);
            }
    for (int k = 0; k < Nz - 1; ++k)
        for (int j = 1; j < Ny - 1; ++j)
            for (int i = 1; i < Nx - 1; ++i)    // z edges
            {
                const bool a = F[node(i, j, k)] > iso, b = F[node(i, j, k + 1)] > iso;
                if (a == b) continue;
                quad(vid[cell(i - 1, j - 1, k)], vid[cell(i, j - 1, k)], vid[cell(i, j, k)], vid[cell(i - 1, j, k)], !a);
            }
    // Taubin smoothing (shrink, then inflate) removes particle noise without shrinking the water;
    // points on the glass stay on the glass
    {
        const size_t nv = M.v.size() / 3;
        std::vector<std::vector<int>> nb(nv);
        for (size_t f = 0; f < M.q.size(); f += 4)
            for (int e = 0; e < 4; ++e)
            {
                const int a = M.q[f + e], b = M.q[f + (e + 1) % 4];
                nb[a].push_back(b); nb[b].push_back(a);
            }
        const double L[3] = {P.Lx, P.Ly, P.Lz};
        std::vector<float> tmp(M.v.size());
        for (int pass = 0; pass < 6; ++pass)
        {
            const double lam = (pass % 2 == 0) ? 0.5 : -0.53;
#pragma omp parallel for schedule(static)
            for (size_t i = 0; i < nv; ++i)
            {
                for (int a = 0; a < 3; ++a) tmp[3 * i + a] = M.v[3 * i + a];
                if (nb[i].empty()) continue;
                double avg[3] = {0, 0, 0};
                for (int j : nb[i]) for (int a = 0; a < 3; ++a) avg[a] += M.v[3 * j + a];
                for (int a = 0; a < 3; ++a)
                {
                    const double cur = M.v[3 * i + a];
                    const bool on_wall = cur <= 1e-6 || cur >= L[a] - 1e-6;
                    if (on_wall) continue;
                    double nvx = cur + lam * (avg[a] / nb[i].size() - cur);
                    tmp[3 * i + a] = (float)std::clamp(nvx, 0.0, L[a]);
                }
            }
            M.v.swap(tmp);
        }
    }
    // enclosed volume (divergence theorem); positive when the normals point outward
    double vol = 0;
    for (size_t f = 0; f < M.q.size(); f += 4)
    {
        const float *a = &M.v[3 * M.q[f]], *b = &M.v[3 * M.q[f + 1]], *c = &M.v[3 * M.q[f + 2]], *d = &M.v[3 * M.q[f + 3]];
        auto tet = [](const float *p, const float *q, const float *r) {
            return (p[0] * (q[1] * r[2] - q[2] * r[1]) - p[1] * (q[0] * r[2] - q[2] * r[0]) + p[2] * (q[0] * r[1] - q[1] * r[0])) / 6.0;
        };
        vol += tet(a, b, c) + tet(a, c, d);
    }
    M.volume = vol;
    return M;
}

// ---------------------------------------------------------------------------
// Output (Blender axes: X = along the tank, Y = depth, Z = up). Swapping y and z
// mirrors the mesh, so the quad order is reversed to keep normals pointing out.
// ---------------------------------------------------------------------------
static void write_mesh(const fs::path &file, const Mesh &M)
{
    std::ofstream f(file, std::ios::binary);
    const int nv = (int)(M.v.size() / 3), nq = (int)(M.q.size() / 4);
    f.write("WMSH", 4);
    f.write((const char *)&nv, 4); f.write((const char *)&nq, 4);
    std::vector<float> v(M.v.size());
    for (int i = 0; i < nv; ++i) { v[3 * i] = M.v[3 * i]; v[3 * i + 1] = M.v[3 * i + 2]; v[3 * i + 2] = M.v[3 * i + 1]; }
    std::vector<int> q(M.q.size());
    for (int i = 0; i < nq; ++i) { q[4 * i] = M.q[4 * i]; q[4 * i + 1] = M.q[4 * i + 3]; q[4 * i + 2] = M.q[4 * i + 2]; q[4 * i + 3] = M.q[4 * i + 1]; }
    f.write((const char *)v.data(), 4 * v.size());
    f.write((const char *)q.data(), 4 * q.size());
}
static void write_white(const fs::path &file, const std::vector<White> &W)
{
    std::ofstream f(file, std::ios::binary);
    const int n = (int)W.size();
    f.write("FOAM", 4);
    f.write((const char *)&n, 4);
    std::vector<float> xyz(3 * (size_t)n), life(n);
    std::vector<uint8_t> type(n);
    for (int i = 0; i < n; ++i)
    {
        xyz[3 * i] = W[i].x; xyz[3 * i + 1] = W[i].z; xyz[3 * i + 2] = W[i].y;
        life[i] = std::clamp(W[i].life / W[i].maxlife, 0.f, 1.f);
        type[i] = W[i].type;
    }
    f.write((const char *)xyz.data(), 4 * xyz.size());
    f.write((const char *)type.data(), n);
    f.write((const char *)life.data(), 4 * (size_t)n);
}

int main(int argc, char **argv)
{
    Params P = parse(argc, argv);
    fs::create_directories(P.out);
    Sim S(P);
    const int nframes = (int)std::lround(P.seconds * P.fps);
    const bool on_gpu = S.gpu != nullptr;
    std::printf("Tank %.2f x %.2f x %.2f m, water %.2f m deep | grid %d x %d x %d (h = %.1f mm) | %zu particles\n",
                P.Lx, P.Ly, P.Lz, P.depth, P.nx, P.ny, P.nz, P.h * 1000, S.p.n());
    std::printf("Shaking %.1f cm at %.3f Hz (first sloshing mode) for %.1f s | %d frames at %.0f fps | pressure solve: %s\n",
                P.shake_amp * 100, P.shake_freq, P.shake_time, nframes, P.fps, on_gpu ? "GPU (gpu_cg)" : "CPU (Jacobi PCG)");
    {
        std::ofstream sc(fs::path(P.out) / "scene.txt");
        sc << "Lx " << P.Lx << "\nLy " << P.Lz << "\nLz " << P.Ly << "\n";   // Blender axes: Y = depth, Z = height
        sc << "depth " << P.depth << "\nfps " << P.fps << "\nframes " << nframes + 1 << "\n";
        sc << "grid " << P.nx << " " << P.ny << " " << P.nz << "\nh " << P.h << "\nparticles " << S.p.n() << "\n";
        sc << "shake " << P.shake_amp << " " << P.shake_freq << " " << P.shake_time << "\n";
        sc << "solver " << (on_gpu ? "gpu" : "cpu") << "\n";
    }
    std::ofstream log(fs::path(P.out) / "frames.txt");
    log << "# frame time tank_x steps unknowns nnz cg_iters solve_ms assemble_ms max_div white mesh_verts mesh_volume\n";
    const double water_volume = P.Lx * P.Lz * P.depth;

    auto t_start = std::chrono::steady_clock::now();
    long long total_iters = 0;
    double total_solve = 0;
    double t = 0;
    for (int frame = 0; frame <= nframes; ++frame)
    {
        int steps = 0;
        if (frame > 0)
        {
            const double t_next = frame / P.fps;
            while (t < t_next - 1e-9)
            {
                const double vmax = S.max_speed();
                double dt = std::min(P.cfl * P.h / std::max(vmax, 1e-3), 1.0 / P.fps);
                dt = std::min(dt, t_next - t);
                S.step(dt, t);
                t += dt;
                ++steps;
            }
        }
        Mesh M = surface(S);
        char name[64];
        std::snprintf(name, sizeof name, "water_%04d.bin", frame);
        write_mesh(fs::path(P.out) / name, M);
        std::snprintf(name, sizeof name, "foam_%04d.bin", frame);
        write_white(fs::path(P.out) / name, S.white);
        const double div = frame > 0 ? S.max_divergence() : 0.0;
        log << frame << " " << t << " " << tank_x(P, t) << " " << steps << " " << S.last_unknowns << " " << S.last_nnz << " "
            << S.frame_iters << " " << S.frame_solve_ms << " " << S.frame_assemble_ms << " " << div << " " << S.white.size()
            << " " << M.v.size() / 3 << " " << M.volume << "\n";
        log.flush();
        total_iters += S.frame_iters;
        total_solve += S.frame_solve_ms;
        const double el = std::chrono::duration<double>(std::chrono::steady_clock::now() - t_start).count();
        std::printf("frame %4d/%d  t=%5.2fs  steps %2d  unknowns %7d  CG its %5lld  solve %8.1f ms  "
                    "volume %5.1f%%  foam %7zu  elapsed %6.0fs\n",
                    frame, nframes, t, steps, S.last_unknowns, S.frame_iters, S.frame_solve_ms,
                    100 * M.volume / water_volume, S.white.size(), el);
        std::fflush(stdout);
        S.frame_iters = 0; S.frame_solve_ms = 0; S.frame_assemble_ms = 0;
    }
    const double el = std::chrono::duration<double>(std::chrono::steady_clock::now() - t_start).count();
    std::printf("Done: %d frames in %.0f s | pressure solves: %lld CG iterations, %.1f s on the %s | output in %s/\n",
                nframes + 1, el, total_iters, total_solve / 1000, on_gpu ? "GPU" : "CPU", P.out.c_str());
    return 0;
}
